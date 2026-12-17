"""Cross-check printed numerator signs using independent boxes, OCR and ink."""

import re

import pymupdf as fitz

from .inference import raster
from .math_context import MARGIN, MAX_ASPECT, expand
from .parse import rounded
from .quality import math_symbols
from .scan_math_regions import components
from .verify_math import linear

FRACTION = re.compile(r"\[([a-zA-Z0-9]+-[a-zA-Z0-9]+)/(\d{1,3})\]")


def plus_stroke(page, box):
    # Require a separate, cross-shaped component with ink above and below the bar.
    for c in components(page, box, dark=True):
        if (
            not 0.31 * box.height < c.width < 0.83 * box.height
            or not 0.65 * c.width < c.height < 1.42 * c.width
        ):
            continue
        if not box.x0 + box.width * 0.2 < c.x0 or not c.x1 < box.x1 - box.width * 0.09:
            continue
        patch = raster(page, c, 6).min(axis=2) < 165
        h, w = patch.shape
        a, b = int(patch.sum(1).argmax()), int(patch.sum(0).argmax())
        if (
            0.23 * h < a < 0.77 * h
            and 0.23 * w < b < 0.77 * w
            and patch[a, :].mean() > 0.72
            and patch[:, b].mean() > 0.72
            and patch.mean() < 0.65
        ):
            return True
    return False


def check_fractions(page, spans, regions, models, issues):
    budget = 24
    for s in spans:
        expr = s.get("expr", "")
        if (
            not expr
            or s.get("system")
            or s.get("parts")
            or s.get("lead")
            or s.get("trail")
            or s["source"] != "ocr"
            or math_symbols(expr) != s["text"]
        ):
            continue
        r = fitz.Rect(s["box"])
        if r.is_empty or r.width / r.height > MAX_ASPECT:
            continue
        subs = list(FRACTION.finditer(expr))
        if not subs:
            continue
        items = [
            v
            for v in regions
            if r.contains((v.tl + v.br) * 0.5)
            and 0.21 * r.height < v.height < 0.75 * r.height
        ]
        for m in subs:
            if budget <= 0:
                return
            old, den = m.groups()
            if expr.count("[" + old + "/" + den + "]") != 1:
                continue
            proposed = old.replace("-", "+")
            # Repeating numerators, or a second fraction with the same denominator
            # and operands, cannot be located safely by text alone.
            if expr.count(old) != 1 or proposed in expr:
                continue
            for top in items:
                if (
                    top.y1 > r.y0 + 0.61 * r.height
                    or top.width < 1.36 * top.height
                    or top.width > 8 * top.height
                ):
                    continue
                below = [
                    v
                    for v in items
                    if 0.03 * r.height < v.y0 - top.y1 < 0.39 * r.height
                    and abs(v.x0 + v.x1 - top.x0 - top.x1) < top.width * 0.4
                    and v.width < top.width * 0.92
                ]
                if len(below) != 1:
                    continue
                bottom = below[0]
                budget -= 1
                t, c = models.recognize(raster(page, top, 4))
                if linear(t) != proposed or c < 0.93:
                    continue
                d, q = models.recognize(raster(page, bottom, 4))
                if linear(d) != den or q < 0.93:
                    continue
                t2, c2 = models.recognize(
                    raster(page, expand(top, top.height, MARGIN / 2) & page.rect, 5)
                )
                if linear(t2) != proposed or c2 < 0.90 or not plus_stroke(page, top):
                    issues.append(
                        dict(
                            page=page.number + 1,
                            code="math_uncertain",
                            box=rounded(top),
                            reason="fraction_sign",
                        )
                    )
                    continue
                before = s["expr"]
                val = before[: m.start(1)] + proposed + before[m.end(1) :]
                s.setdefault("sign_checks", []).append(
                    dict(
                        original=before,
                        updated=val,
                        numerator=rounded(top),
                        denominator=rounded(bottom),
                        readings=[[t, c], [t2, c2], [d, q]],
                    )
                )
                s.update(expr=val, text=math_symbols(val))
                issues.append(
                    dict(
                        page=page.number + 1,
                        code="verified_math",
                        box=rounded(top),
                        reason="fraction_sign",
                    )
                )
                break

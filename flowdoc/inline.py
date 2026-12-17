"""Inline math recovery on scans. Re-read only gaps with no OCR owner."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .fraction_rows import blank_fraction, series
from .inference import raster
from .math_scan import infer_expr, split_row
from .parse import inside, overlap, rounded


def bars(page, region):
    image = raster(page, region, 6)
    h, w = image.shape[:2]
    mask = np.uint8(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 150)
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, width, height, area in components[1:]:
        if not (
            0.25 * h < width < 1.05 * h
            and height < 0.12 * h
            and 0.34 < (y + height / 2) / h < 0.69
            and area > width * height * 0.50
        ):
            continue
        x, y, width, height = map(int, (x, y, width, height))
        # Both sides of the separator must contain a glyph. Exclude equals signs.
        above = mask[:y, x : x + width]
        below = mask[y + height :, x : x + width]
        if min(np.count_nonzero(a.any(axis=1)) for a in (above, below)) < h * 0.16:
            continue
        a, b, _, d = region
        yield rounded(
            [a + x / 6 - 0.35, b - 0.55, a + (x + width) / 6 + 0.35, d + 0.55]
        )


def gap_text(page, models, left, right, cy, em):
    if not 1.9 * em < right - left < 20 * em:
        return
    candidates = []
    for height in (1.32, 1.5):
        im = raster(page, [left, cy - height * em / 2, right, cy + height * em / 2])
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        if (gray < 155).mean() < 0.055:
            return
        text, score = models.recognize(im)
        if score < 0.96 or "#" in text or not re.search(r"\d|[一-鿿]", text):
            return
        candidates.append((text, score))
    if candidates[0][0] == candidates[1][0]:
        return candidates[0]


def fill_gaps(page, spans, added, models, em, blocked):
    for f in added:
        a, b, c, d = f["box"]
        cy = (b + d) / 2
        for sign in (-1, 1):
            edge = c if sign == 1 else a
            others = [
                s
                for s in spans
                if s is not f
                and abs(sum(s["box"][1::2]) / 2 - cy) < em * 0.61
                and (sum(s["box"][::2]) / 2 - edge) * sign > 0
            ]
            if not others:
                continue
            nearest = min(
                others, key=lambda s: abs(s["box"][0 if sign == 1 else 2] - edge)
            )
            left, right = (
                (c, nearest["box"][0]) if sign == 1 else (nearest["box"][2], a)
            )
            box = rounded([left, cy - 0.65 * em, right, cy + 0.65 * em])
            if right - left < em * 1.9 or any(overlap(box, r) > 0.05 for r in blocked):
                continue
            if any(overlap(s["box"], box) > 0.15 for s in spans):
                continue
            result = gap_text(page, models, left, right, cy, em)
            if not result and sign == -1 and right - left > 3 * em:
                # Isolated multiple-choice labels beside stacked fractions are
                # sometimes outside the detector box. Never infer labels by sequence.
                readings = [
                    models.recognize(
                        raster(
                            page,
                            [right - width * em, cy - 0.7 * em, right, cy + 0.7 * em],
                        )
                    )
                    for width in (1.6, 1.85)
                ]
                if (
                    readings[0][0] == readings[1][0]
                    and min(q for _, q in readings) > 0.985
                    and re.fullmatch("[A-H][.．]", readings[0][0])
                ):
                    result = readings[0]
                    box[0] = round(right - 1.6 * em, 2)
            if result:
                text, score = result
                spans.append(
                    dict(
                        id=f["id"] + ("L" if sign == -1 else "R"),
                        box=box,
                        source="ocr",
                        vertical=False,
                        y=f["y"],
                        size=em,
                        text=text,
                        confidence=score,
                        method="rec6_gap",
                    )
                )


def compound(page, r, spans, models, em, index):
    """Read adjacent fractions and the operators between them as one Word equation."""
    hit = [
        s
        for s in spans
        if inside(s, r) or overlap(s["box"], r) > 0.28 or overlap(r, s["box"]) > 0.18
    ]
    if not hit or any(
        s.get("expr") or s["source"] != "ocr" or re.search("[一-鿿]", s["text"])
        for s in hit
    ):
        return
    prefix = None
    extended = False
    for s in hit:
        x, y, u, v = s["box"]
        if u > r.x1 + em * 0.8:
            return
        if x < r.x0 - em * 0.8:
            if (
                "=" in s["text"]
                and x > r.x0 - em * 3
                and re.fullmatch(r"[0-9xXr.:÷+=-]+", s["text"])
            ):
                r = fitz.Rect(x, r.y0, max(u, r.x1), r.y1)
                extended = True
                continue
            m = re.match(r"^[（(]\d{1,2}[）)]", s["text"])
            if not m or prefix:
                return
            prefix = dict(s, text=m[0], box=[x, y, r.x0 - 0.2, v])
    box = rounded((r + (-0.45, -0.45, 0.45, 0.45)) & page.rect)
    if extended:
        if any(inside(s, box) and s not in hit for s in spans):
            return
        row = split_row(page, r, em)
        if len(row) != 1:
            return
        box, img = row[0]
    else:
        img = raster(page, box, 5)
    result = infer_expr(models, img, "".join(s["text"] for s in hit))
    if not result or result["votes"] < 2 or result["confidence"] < 0.94:
        return
    expr = result["expr"]
    fracs = re.findall(r"\[(\d+)/(\d+)\]", expr)
    if len(fracs) < 2 or not re.search(r"[+×÷=:<>-]", expr):
        return
    plain = re.sub(r"\[(\d+)/(\d+)\]", r"\1\2", expr)
    if any(c in plain for c in "{}_^/"):
        return
    digits = re.sub(r"\D", "", plain)
    streams = [digits] + ["".join(row) for row in zip(*fracs)]
    if any(
        all(num not in stream for stream in streams)
        for s in hit
        if s["confidence"] > 0.94
        for num in re.findall(r"\d+", s["text"])
    ):
        return
    if prefix and expr.startswith(prefix["text"]):
        return
    for s in hit:
        spans.remove(s)
    if prefix:
        spans.append(prefix)
    item = dict(
        id=f"{page.number + 1}:inline.{index}",
        box=box,
        source="ocr",
        vertical=False,
        text=plain,
        initial=hit,
        method="inline",
        size=em,
        y=round((r.y0 + r.y1) / 2 + em * 0.4, 2),
        **result,
    )
    spans.append(item)
    return item


def recover_inline(page, layout, spans, models, issues):
    em = round(median([s["size"] for s in spans if s["size"] > 5] or [9]), 2)
    blocked = [
        r["box"]
        for r in layout
        if r["type"] in ("table", "image", "chart", "display_formula")
    ]
    added = []
    for region in layout:
        if region["type"] != "inline_formula" or region["score"] < 0.50:
            continue
        r = fitz.Rect(region["box"])
        if not 1.32 * em < r.height < 3.3 * em or r.width > 10 * em:
            continue
        if any(overlap(r, b) > 0.25 for b in blocked):
            continue
        candidates = list(bars(page, region["box"]))
        if len(candidates) >= 3:
            item = series(page, r, spans, models, em, len(added), bars)
            if item:
                added.append(item)
                continue
        if len(candidates) <= 1 and r.width >= 0.85 * r.height:
            item = blank_fraction(page, r, spans, models, em, len(added))
            if item:
                added.append(item)
                continue
        if len(candidates) > 1 and r.width > r.height * 1.2:
            item = compound(page, r, spans, models, em, len(added))
            if item:
                added.append(item)
                continue
        for box in candidates:
            a, b, c, d = box
            hit = [
                s
                for s in spans
                if inside(s, box)
                or overlap(s["box"], box) > 0.38
                or overlap(box, s["box"]) > 0.45
            ]
            if any(s.get("expr") or s["source"] != "ocr" for s in hit):
                continue
            prefix = None
            labels = []
            for s in hit:
                if (
                    re.search("[一-鿿]", s["text"])
                    and s["box"][0] < a - 3 * em
                    and s["box"][2] < c + em * 0.5
                ):
                    x, y, u, v = s["box"]
                    val, q = models.recognize(raster(page, [x, y, a, v], 5))
                    if (
                        q < 0.95
                        or "".join(val.split()) != "".join(s["text"].split())
                        or prefix
                    ):
                        break
                    prefix = dict(s, box=[x, y, a - 0.1, v])
                elif (
                    re.fullmatch(r"[A-D][.．]%?", s["text"])
                    and s["box"][0] < a - em * 0.7
                ):
                    prefix = dict(
                        s,
                        box=[s["box"][0], s["box"][1], a - 0.25, s["box"][3]],
                        text=s["text"].rstrip("%"),
                    )
                elif (
                    re.fullmatch("[0-9π]{1,4}", s["text"])
                    and overlap(s["box"], box) > 0.53
                ):
                    labels.append(s["text"])
                else:
                    break
            else:
                if not hit and any(overlap(box, s["box"]) > 0.25 for s in spans):
                    continue
                result = infer_expr(models, raster(page, box, 6), "")
                if (
                    (not result or result["votes"] < 2)
                    and prefix
                    and re.search("[一-鿿]", prefix["text"])
                ):
                    result = infer_expr(
                        models, raster(page, fitz.Rect(box) + (-1, 0, 1, 0), 5), ""
                    )
                if not result or result["votes"] < 2 or result["confidence"] < 0.9:
                    continue
                m = re.fullmatch(r"\[([0-9]{1,3}|π)/([1-9]\d{0,2}|π)\]", result["expr"])
                if not m:
                    continue
                plain = m[1] + m[2]
                if not all(value in plain for value in labels):
                    continue
                for s in hit:
                    spans.remove(s)
                if prefix:
                    spans.append(prefix)
                item = dict(
                    id=f"{page.number + 1}:inline.{len(added)}",
                    box=box,
                    source="ocr",
                    vertical=False,
                    text=plain,
                    initial=hit,
                    method="inline",
                    size=em,
                    y=round((b + d) / 2 + em * 0.40, 2),
                    **result,
                )
                added.append(item)
                spans.append(item)
    if added:
        fill_gaps(page, spans, added, models, em, blocked)
        issues.append(
            dict(
                page=page.number + 1, code="inline_review", ids=[s["id"] for s in added]
            )
        )

"""Find narrow marginal strips and uncovered scan ink independently of OCR scores."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .blanks import recover_sparse_blanks
from .inference import raster
from .parse import inside, overlap, rounded
from .scan_math_regions import components, extent


def rotated_strip(page, spans, models, issues):
    """A dashed binding line can break a vertical inscription into single glyphs."""
    w, h = page.rect.width, page.rect.height
    for left in (True, False):
        margin = [
            s
            for s in spans
            if (s["box"][2] < w * 0.12 if left else s["box"][0] > w * 0.88)
        ]
        if sum(s.get("vertical", False) for s in margin) < 2:
            continue
        singles = [
            s
            for s in margin
            if not s.get("vertical")
            and not s.get("expr")
            and s["source"] == "ocr"
            and re.fullmatch("[一-鿿]", s["text"])
            and 0.55
            < fitz.Rect(s["box"]).width / max(1, fitz.Rect(s["box"]).height)
            < 1.5
        ]
        for a in singles:
            r = fitz.Rect(a["box"])
            if not 4 < r.width < 35 or r.width > h / 30:
                continue
            marks = [
                s
                for s in singles
                if abs(sum(s["box"][::2]) - r.x0 - r.x1) < r.width * 0.85
            ]
            if len(marks) < 2:
                continue
            line = extent([fitz.Rect(s["box"]) for s in marks])
            if line.height < 0.25 * h or line.width > r.width * 2:
                continue
            if any(inside(s, line) and s not in marks for s in spans):
                continue
            # Include symbols with no OCR box. Tiny dash segments do not qualify.
            ink = components(page, line + (-1.2, -1.2, 1.2, 1.2), z=4)
            main = [
                v
                for v in ink
                if v.width > r.width * 0.62
                and r.height * 0.6 < v.height < r.height * 1.6
            ]
            if not len(marks) <= len(main) <= 8:
                continue
            main.sort(key=lambda v: v.y0, reverse=left)
            if any(abs(a.y0 - b.y0) < r.height * 2 for a, b in zip(main, main[1:])):
                continue
            if not all(any(inside(m, v + (-1, -1, 1, 1)) for v in main) for m in marks):
                continue
            if not sum(v.height < r.height * 0.36 for v in ink) > 8:
                continue
            result = []
            scores = []
            for v in main:
                reads = [
                    models.recognize(
                        np.rot90(
                            raster(page, v + (-pad, -pad, pad, pad), z),
                            3 if left else 1,
                        )
                    )
                    for pad, z in ((0.4, 6), (1.1, 5), (1.6, 6))
                ]
                letters = [
                    t for t, q in reads if re.fullmatch("[一-鿿]", t) and q > 0.9
                ]
                if len(letters) < 2 or len(set(letters)) != 1:
                    break
                result.append(letters[0])
                scores.append(max(q for t, q in reads if t == letters[0]))
            if len(result) != len(main):
                continue
            if any(m["confidence"] > 0.95 and m["text"] not in result for m in marks):
                continue
            for m in marks:
                spans.remove(m)
            box = rounded(extent(main))
            spans.append(
                dict(
                    id=f"{page.number + 1}:strip.{int(left)}",
                    box=box,
                    size=r.height,
                    y=box[3],
                    text="".join(result),
                    method="margin_strip",
                    initial=marks,
                    source="ocr",
                    vertical=True,
                    confidence=min(scores),
                    glyph_boxes=[rounded(v) for v in main],
                )
            )
            issues.append(
                dict(
                    code="margin_strip",
                    page=page.number + 1,
                    box=box,
                    added=len(result) - len(marks),
                )
            )
            break


def uncovered(page, spans, layout):
    """Return line-shaped unclaimed areas, never a transcription by inference."""
    region = page.rect
    if (
        region.is_empty
        or region.get_area() > 5500000
        or max(region.width, region.height) > 4200
    ):
        return
    em = median(
        [
            fitz.Rect(s["box"]).height
            for s in spans
            if not s.get("vertical")
            and len(s["text"]) >= 6
            and re.search("[一-鿿]", s["text"])
            and 4 <= fitz.Rect(s["box"]).height <= 50
        ]
        or [12]
    )
    z = min(3, 2800 / max(region.width, region.height))
    px = page.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY, alpha=False)
    mask = np.uint8(
        np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width) < 156
    )
    blocked = [
        d["box"]
        for d in layout
        if d["type"]
        in (
            "image",
            "table",
            "chart",
            "seal",
            "header_image",
            "footer_image",
            "display_formula",
        )
        and d["score"] > 0.48
    ]
    for box in [s["box"] for s in spans] + blocked:
        a, b, c, d = box
        mask[
            max(0, int((b - 0.12 * em) * z)) : int((d + 0.12 * em) * z) + 1,
            max(0, int((a - 0.1 * em) * z)) : int((c + 0.1 * em) * z) + 1,
        ] = 0
    joined = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((max(1, round(0.18 * em * z)), max(2, round(0.68 * em * z))), np.uint8),
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    for x, y, w, h, _ in sorted(stats[1:], key=lambda b: -int(b[2])):
        if not (
            3.8 * em * z < w < 70 * em * z
            and 0.52 * em * z < h < 1.6 * em * z
            and w > 4 * h
        ):
            continue
        ink = mask[y : y + h, x : x + w]
        if not 0.07 < ink.mean() < 0.63 or ink.mean(axis=1).max() > 0.84:
            continue
        r = fitz.Rect(float(x) / z, float(y) / z, float(x + w) / z, float(y + h) / z)
        if any(overlap(r, s["box"]) > 0.03 or inside(s, r) for s in spans):
            continue
        if any(overlap(r, b) > 0.05 for b in blocked):
            continue
        yield (r + (-0.08 * em, -0.12 * em, 0.08 * em, 0.12 * em)) & page.rect


def audit_page(page, spans, layout, models, issues):
    rotated_strip(page, spans, models, issues)
    recover_sparse_blanks(page, spans, layout, models, issues)
    for i, r in enumerate(uncovered(page, spans, layout)):
        if i >= 10:
            issues.append(dict(code="coverage_limit", page=page.number + 1))
            break
        box = rounded(r)
        reads = [
            models.recognize(
                raster(page, (r + (-p, -p, p, p)) & page.rect, min(z, 60 / r.height))
            )
            for p, z in ((0, 4), (0.85, 5))
        ]
        text = "".join(reads[0][0].split())
        score = min(q for t, q in reads)
        if (
            score < 0.94
            or text != "".join(reads[1][0].split())
            or len(re.findall("[一-鿿]", text)) < 3
            or not 0.5 * r.width / r.height < len(text) < 2.7 * r.width / r.height
            or any(
                text in s["text"] and abs(s["y"] - r.y1) < r.height * 1.4 for s in spans
            )
        ):
            issues.append(
                dict(code="coverage_uncertain", page=page.number + 1, box=box)
            )
            continue
        spans.append(
            dict(
                id=f"{page.number + 1}:ink.{i}",
                text=text,
                box=box,
                source="ocr",
                vertical=False,
                y=round(r.y1 - 0.14 * r.height, 2),
                size=round(0.84 * r.height, 2),
                method="uncovered_line",
                confidence=score,
                readings=reads,
            )
        )
        issues.append(dict(code="recovered_line", page=page.number + 1, box=box))

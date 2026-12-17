"""Read underlined, numbered answer slots from local ink geometry."""

import re
from collections import Counter
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_scan import infer_expr
from .parse import inside, overlap, rounded


def slots(page, box, em):
    region = (fitz.Rect(box) + (-1, -2, 2, 3)) & page.rect
    gray = cv2.cvtColor(raster(page, region, 6), cv2.COLOR_RGB2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 168))
    candidates = []
    for x, y, w, h, _ in stats[1:]:
        if not 2.6 * em < w / 6 < 6.5 * em or h > 0.07 * w:
            continue
        # Require a solid upright triangle and parentheses above the line.
        for a, b, u, v, area in stats[1:]:
            if (
                not 0.14 * w < u < 0.28 * w
                or not 0.75 * u < v < 1.35 * u
                or not 0.36 < area / (u * v) < 0.68
            ):
                continue
            if (
                not 0 <= y - (b + v) <= 0.06 * w
                or abs(a + u / 2 - x - w / 2) > 0.09 * w
            ):
                continue
            tri = gray[b : b + v, a : a + u] < 168
            if tri[: v // 3].sum() > tri[-(v // 3) :].sum() * 0.48:
                continue
            sides = [
                j + dx / 2
                for j, k, dx, dy, _ in stats[1:]
                if abs(k - b) < v * 0.25 and 0.73 * v < dy < 1.33 * v
            ]
            if not all(
                any(abs(z - x - f * w) < 0.085 * w for z in sides) for f in (0.2, 0.8)
            ):
                continue
            left = (int(region.x0 * 6) + int(x)) / 6
            top = (int(region.y0 * 6) + int(y + h)) / 6
            candidates.append((left, top, float(w) / 6))
            break
    if (
        len(candidates) > 1
        and max(b for _, b, _ in candidates) - min(b for _, b, _ in candidates)
        < em * 0.45
    ):
        return sorted(candidates)
    return []


def label(page, models, left, bottom, width):
    center = left + width / 2
    size = width * 0.12
    if bottom + size * 1.95 > page.rect.y1:
        return
    outer = []
    for w, y, h in (
        (1, 0.08, 1.83),
        (1.2, 0.05, 1.65),
        (1, -0.05, 1.9),
        (1, 0.02, 1.8),
    ):
        val, conf = models.recognize(
            raster(
                page,
                [
                    center - w * size,
                    bottom + size * y,
                    center + w * size,
                    bottom + size * h,
                ],
                9,
            )
        )
        if re.fullmatch("[①-⑳]", val):
            outer.append((val, conf))
    # Check the digit independently of the surrounding ring.
    digits = []
    for y in (0.34, 0.39, 0.45):
        crop = raster(
            page,
            [
                center - 0.40 * size,
                bottom + y * size,
                center + 0.40 * size,
                bottom + (1.04 + y) * size,
            ],
            10,
        )
        pad = max(2, round(size * 1.55))
        crop = cv2.copyMakeBorder(
            crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
        )
        val, conf = models.recognize(crop)
        if re.fullmatch("[1-9]", val) and (
            conf > 0.975
            or (
                conf > 0.95
                and sum(v == chr(ord("①") + int(val) - 1) for v, _ in outer) >= 2
            )
        ):
            digits.append(chr(ord("①") + int(val) - 1))
    if digits and Counter(digits).most_common(1)[0][1] >= 2:
        digit = Counter(digits).most_common(1)[0][0]
        if not outer or (
            max(q for v, q in outer) > 0.995 and all(v != digit for v, _ in outer)
        ):
            return
        return digit
    if (
        len(outer) >= 2
        and len({v for v, _ in outer}) == 1
        and (
            max(q for v, q in outer) > 0.6
            or (len(outer) >= 3 and max(q for v, q in outer) > 0.55)
        )
    ):
        return outer[0][0]


def term(page, models, start, left, bottom, em):
    # Isolate one left operand. Remove lower indices and remnants of other rows.
    rect = (
        fitz.Rect(start, bottom - 2.13 * em, left - 0.35, bottom + 0.75 * em)
        & page.rect
    )
    if rect.width < em:
        return
    im = raster(page, rect, 6).copy()
    ink = np.uint8(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) < 160)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = [
        i
        for i, (x, y, w, h, area) in enumerate(stats)
        if i
        and area > 6
        and w > 2
        and h > 1
        and y + h > em * 5
        and y < len(im) - 1.6 * em
        and y > 0
    ]
    if not keep:
        return
    mask = np.isin(lab, keep)
    ys, xs = np.where(mask)
    im[(lab != 0) & ~mask] = 255
    im = im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if im.shape[1] < 10:
        return
    texts = []
    for pad in (4, 9):
        val, q = models.recognize(
            cv2.copyMakeBorder(
                im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
        )
        val = val.replace(" ", "").replace("−", "-")
        if q > 0.885 and re.fullmatch(r"[+\-]?\d[\d.+×÷=-]*[×÷=+-]", val):
            texts.append(val)
    if len(texts) == 2 and texts[0] == texts[1]:
        return texts[0]
    candidate = infer_expr(models, im, "")
    if (
        candidate
        and candidate["votes"] >= 2
        and re.fullmatch(r"[\d\[\]/×÷+=.()-]+[=×÷+-]", candidate["expr"])
    ):
        return candidate["expr"]


def recover_answers(page, layout, spans, models, issues):
    em = median([s["size"] for s in spans if s["size"] > 5] or [9])
    for idx, d in enumerate(layout):
        if d["type"] != "display_formula" or d["score"] < 0.5:
            continue
        r = fitz.Rect(d["box"])
        if not 1.2 * em < r.height < 4.8 * em or r.width < 7 * em:
            continue
        bars = slots(page, r, em)
        if not bars:
            continue
        y = median(b for _, b, _ in bars)
        window = fitz.Rect(r.x0 - 1, y - 1.9 * em, r.x1 + 1, y + 0.94 * em)
        hit = [s for s in spans if inside(s, window)]
        if not hit or any(
            s.get("expr")
            or s["source"] != "ocr"
            or overlap(s["box"], window) < 0.5
            or re.search("[一-鿿]", s["text"])
            for s in hit
        ):
            continue
        # A neighboring row's circled index may touch the current row.
        hit = [
            s
            for s in hit
            if sum(s["box"][1::2]) / 2 > y - em * 1.4
            or not re.fullmatch("[①-⑳?]", s["text"])
        ]
        if not hit:
            continue
        parts = []
        start = r.x0 - 1
        for left, bottom, width in bars:
            number = label(page, models, left, bottom, width)
            value = term(page, models, start, left, bottom, em)
            if not number or not value:
                break
            parts.append((value, number))
            start = left + width
        if len(parts) != len(bars) or len({n for _, n in parts}) != len(parts):
            continue
        expr = ""
        for value, number in parts:
            if expr and not value.startswith(("+", "-", "×", "÷")):
                expr += "　　"
            expr += value + "(▲)" + number
        text = re.sub(r"\[(\d+)/(\d+)\]", r"\1\2", expr)
        if any(
            v not in text
            for s in hit
            if s["confidence"] > 0.9
            for v in re.findall(r"\d+(?:\.\d+)?", s["text"])
        ):
            continue
        for s in hit:
            spans.remove(s)
        spans.append(
            dict(
                id=f"{page.number + 1}:slots.{idx}",
                source="ocr",
                method="numbered_slots",
                expr=expr,
                text=text,
                box=rounded(window),
                size=em,
                y=round(y - 1, 2),
                vertical=False,
                confidence=min(s["confidence"] for s in hit),
                initial=hit,
            )
        )
        d["numbered_slots"] = len(bars)
        issues.append(dict(code="slots_review", page=page.number + 1, box=d["box"]))
    for line in list(spans):
        if (
            line.get("expr")
            or line["source"] != "ocr"
            or not re.search("[一-鿿]", line["text"])
        ):
            continue
        blanks = list(re.finditer(r"[（(]\s*▲\s*[）)]", line["text"]))
        if len(blanks) < 2:
            continue
        box = fitz.Rect(line["box"]) + (0, -0.3 * em, 0, 0.6 * em)
        bars = slots(page, box, em)
        if len(bars) != len(blanks):
            continue
        labels = [label(page, models, *bar) for bar in bars]
        if not all(labels) or len(set(labels)) != len(labels):
            continue
        previous = []
        for (x, y, w), v in zip(bars, labels):
            rect = fitz.Rect(x + w * 0.28, y, x + w * 0.72, y + em * 1.1)
            previous.extend(
                s
                for s in spans
                if inside(s, rect)
                and s["source"] == "ocr"
                and not s.get("expr")
                and (s["text"] == v or (s["text"] == "?" and s["confidence"] < 0.85))
            )
        if len(previous) != len(bars) or len({s["id"] for s in previous}) != len(bars):
            continue
        value = line["text"]
        for marker, v in reversed(list(zip(blanks, labels))):
            value = value[: marker.start()] + "(▲)" + v + value[marker.end() :]
        for old in previous:
            spans.remove(old)
        line.update(text=value, initial=[dict(line)] + previous, method="prose_slots")
        issues.append(dict(code="slots_review", page=page.number + 1, box=line["box"]))

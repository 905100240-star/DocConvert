"""Scanned fraction lists and fractions containing a printed answer placeholder."""

import re
import unicodedata

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_scan import infer_expr
from .parse import inside, overlap, rounded


def series(page, rect, spans, models, em, index, find_bars):
    """Require a visible separator and two readings for every fraction."""
    region = (rect + (0, 0, 2.4 * em, 0)) & page.rect
    seq = sorted(find_bars(page, list(region)))
    if not 3 <= len(seq) <= 10:
        return
    for l, r in zip(seq, seq[1:]):
        if not 0.2 * em < r[0] - l[2] < 1.5 * em:
            return
        im = raster(page, [l[2], rect.y0, r[0], rect.y1], 6)
        mask = np.uint8(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) < 155)
        components = [
            (x, y, w, h)
            for x, y, w, h, a in cv2.connectedComponentsWithStats(mask)[2][1:]
            if a > 5
        ]
        if len(components) != 1:
            return
        x, y, w, h = components[0]
        if max(w, h) > em * 2.25 or y < mask.shape[0] * 0.48:
            return
    box = [seq[0][0], rect.y0, seq[-1][2], rect.y1]
    hit = [s for s in spans if inside(s, box) or overlap(s["box"], box) > 0.45]
    if not hit or any(
        s.get("expr")
        or s["source"] != "ocr"
        or not re.fullmatch(r"[\d 、.,，]+", s["text"])
        for s in hit
    ):
        return
    if any(overlap(s["box"], box) < 0.65 for s in hit):
        return
    # An isolated dot cannot establish the punctuation system of the page.
    # Preserve the read sequence only if all the measured gaps are accounted for.
    punctuation = "".join(
        re.sub(r"[\d\s]", "", s["text"]) for s in sorted(hit, key=lambda s: s["box"][0])
    )
    if len(punctuation) != len(seq) - 1:
        return
    values = []
    for b in seq:
        result = infer_expr(models, raster(page, b, 6), "")
        if (
            not result
            or result["votes"] < 2
            or result["confidence"] < 0.96
            or not re.fullmatch(r"\[\d{1,3}/[1-9]\d{0,2}\]", result["expr"])
        ):
            return
        values.append(result)
    streams = [
        "".join(line) for line in zip(*(re.findall(r"\d+", v["expr"]) for v in values))
    ]
    if any(
        not any(t in stream for stream in streams)
        for s in hit
        for t in re.findall(r"\d+", s["text"])
    ):
        return
    expr = values[0]["expr"] + "".join(
        sep + v["expr"] for sep, v in zip(punctuation, values[1:])
    )
    item = dict(
        id=f"{page.number + 1}:series.{index}",
        box=box,
        source="ocr",
        method="series",
        vertical=False,
        initial=hit,
        expr=expr,
        text=expr.translate(str.maketrans("", "", "[]/")),
        size=em,
        y=round((rect.y0 + rect.y1) / 2 + em * 0.4, 2),
        confidence=min(v["confidence"] for v in values),
        parts=values,
    )
    for s in hit:
        spans.remove(s)
    spans.append(item)
    return item


def check_context(page, s, models):
    """Never replace a letter with a placeholder on contextual evidence."""
    if s["source"] != "ocr" or s.get("expr"):
        return
    norm = lambda val: unicodedata.normalize("NFKC", "".join(val.split()))
    old = norm(s["text"])
    if not re.fullmatch(r"[\d+×÷()\-]+:", old):
        return
    variants = []
    for pad in (0.5, 1.0):
        new, q = models.recognize(
            raster(page, fitz.Rect(s["box"]) + (-pad, -pad, pad, pad), 6)
        )
        if q < 0.93:
            return
        variants.append(norm(new))
    if variants[0] != variants[1]:
        return
    new = variants[0]
    if new == old[:-1] + "=":
        # A colon can denote a ratio. Confirm two thin and aligned bars
        # before changing it, and preserve all original spacing.
        crop = raster(page, fitz.Rect(s["box"]), 6)
        mask = np.uint8(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) < 155)
        glyphs = cv2.connectedComponentsWithStats(mask)[2][1:]
        bars = sorted(
            [
                (x, y, w, h)
                for x, y, w, h, _ in glyphs
                if w > 3 * h and x + w > mask.shape[1] - mask.shape[0] / 3
            ]
        )
        if len(bars) != 2:
            return
        (x, y, w, h), (a, b, c, d) = bars
        if (
            abs(x - a) > max(h, d)
            or abs(w - c) > max(h, d)
            or not max(h, d) < abs(y - b) < w
        ):
            return
        new = re.sub(r"[:：](?=\s*$)", "=", s["text"])
        s.update(initial=[dict(s)], text=new, method="fraction_context")


def blank_fraction(page, region, spans, models, em, index):
    """Recognize two opposing parentheses with or without a solid triangle."""
    mask = np.uint8(cv2.cvtColor(raster(page, region, 6), cv2.COLOR_RGB2GRAY) < 155)
    height, width = mask.shape
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    for x, y, w, h, area in stats:
        if (
            not 0.75 * height < w < 1.65 * height
            or h > 0.09 * w
            or not 0.35 * height < y < 0.64 * height
        ):
            continue
        x, y, w, h = map(int, (x, y, w, h))
        for top in (False, True):
            components = sorted(
                [
                    (a, b, c, d, n)
                    for a, b, c, d, n in stats
                    if (b < y) == top
                    and x - w * 0.07 < a + c / 2 < x + w * 1.07
                    and d > 0.2 * height
                ]
            )
            if len(components) not in (2, 3):
                continue
            if any(
                not 0.05 * w < c < 0.20 * w or not 0.23 * height < d < 0.47 * height
                for a, b, c, d, n in (components[0], components[-1])
            ):
                continue
            if components[-1][0] - components[0][0] < 0.58 * w:
                continue
            blank = "(　　)"
            if len(components) == 3:
                a, b, c, d, n = components[1]
                if not 0.35 < n / (c * d) < 0.7 or abs(a + c / 2 - x - w / 2) > 0.1 * w:
                    continue
                tri = mask[b : b + d, a : a + c]
                if tri[: d // 3].sum() > 0.5 * tri[-(d // 3) :].sum():
                    continue
                blank = "(▲)"
            left = region.x0 + x / 6
            right = left + w / 6
            line = region.y0 + (y + h / 2) / 6
            box = rounded([left - 1, region.y0, right + 1, region.y1 + 1])
            hit = [s for s in spans if inside(s, box)]
            numbers = [s for s in hit if re.fullmatch(r"\d{1,3}", s["text"])]
            if len(numbers) != 1 or any(
                s.get("expr")
                or s["source"] != "ocr"
                or not re.fullmatch("[0-9 （）()▲]+", s["text"])
                for s in hit
            ):
                continue
            number = numbers[0]
            if ((number["box"][1] + number["box"][3]) / 2 > line) != top:
                continue
            val, q = models.recognize(
                raster(page, fitz.Rect(number["box"]) + (-1, -0.35, 1, 0.45), 6)
            )
            if val != number["text"] or q < 0.91:
                continue
            expr = f"[{blank}/{val}]" if top else f"[{val}/{blank}]"
            item = dict(
                id=f"{page.number + 1}:placeholder.{index}",
                box=box,
                source="ocr",
                method="blank_fraction",
                vertical=False,
                initial=hit,
                expr=expr,
                text=blank + val if top else val + blank,
                size=em,
                y=round(line + em * 0.4, 2),
                confidence=q,
            )
            for s in hit:
                spans.remove(s)
            spans.append(item)
            for s in spans:
                if abs(s["box"][2] - left) < em and abs(s["y"] - item["y"]) < em:
                    check_context(page, s, models)
            # A short equals sign and opening parenthesis can fall entirely
            # between the fraction and the next detected span.
            for s in spans:
                a, b, c, d = s["box"]
                if not (
                    1.5 * em < a - right < 4 * em
                    and abs(s["y"] - item["y"]) < 0.7 * em
                    and s["text"].startswith((")", "）"))
                ):
                    continue
                gap = [right + 0.4, line - 0.68 * em, a, line + 0.68 * em]
                if any(overlap(v["box"], gap) > 0.12 for v in spans):
                    continue
                options = [models.recognize(raster(page, gap, z)) for z in (5, 7)]
                if all(
                    unicodedata.normalize("NFKC", t).strip() == "=(" and score > 0.90
                    for t, score in options
                ):
                    spans.append(
                        dict(
                            id=item["id"] + ".gap",
                            source="ocr",
                            method="fraction_gap",
                            text="=(",
                            size=em,
                            y=item["y"],
                            vertical=False,
                            box=rounded(gap),
                            confidence=min(q for _, q in options),
                        )
                    )
                break
            return item

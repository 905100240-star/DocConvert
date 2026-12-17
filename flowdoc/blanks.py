"""Recover an omitted answer line containing a blank numerator over a printed denominator."""

import re
import unicodedata
from collections import Counter

import pymupdf as fitz

from .inference import raster
from .parse import inside, overlap, rounded
from .scan_math_regions import components, extent


def consensus(page, r, models, minimum=0.9):
    if r.is_empty or r.width > 1000 or r.height > 88 or r.get_area() > 40000:
        return
    vals = []
    for z in (4, 5, 6):
        text, q = models.recognize(raster(page, r, z))
        text = "".join(unicodedata.normalize("NFKC", text).split())
        if text and q >= minimum:
            vals.append((text, q))
    if not vals:
        return
    value, n = Counter(v for v, q in vals).most_common(1)[0]
    if n >= 2:
        return value, min(q for v, q in vals if v == value)


def recover_blank(page, r, den, models):
    em = fitz.Rect(den["box"]).height
    parts = components(page, r + (-0.4, -0.4, 0.4, 1.6), z=4)
    lines = [
        v
        for v in parts
        if 1.9 * em <= v.width < 7 * em
        and v.height < 0.22 * em
        and v.x0 < den["box"][0]
        and v.x1 > den["box"][2]
        and 0 <= den["box"][1] - v.y1 < 0.63 * em
    ]
    if len(lines) != 1:
        return
    rule = lines[0]
    top = [
        b for b in parts if rule.x0 < 0.5 * (b.x0 + b.x1) < rule.x1 and b.y1 <= rule.y0
    ]
    if len(top) != 2 or any(
        not (0.52 * em < v.height < 1.4 * em and v.width < v.height * 0.6) for v in top
    ):
        return
    if extent(top).width < 0.7 * rule.width:
        return
    upper = consensus(page, extent(top) + (-1.1, -1.1, 1.1, 0.6), models, 0.72)
    if not upper or upper[0] != "()":
        return
    bottom = [
        b for b in parts if rule.x0 < 0.5 * (b.x0 + b.x1) < rule.x1 and b.y0 >= rule.y1
    ]
    if not bottom:
        return
    lower = consensus(page, extent(bottom) + (-0.9, -0.4, 0.9, 0.9), models)
    if not lower or lower[0] != den["text"]:
        return
    before = [b for b in parts if b.x1 <= rule.x0]
    after = [b for b in parts if b.x0 >= rule.x1]
    if (
        not before
        or not after
        or len(parts) != 1 + len(before) + len(after) + len(top) + len(bottom)
    ):
        return
    left = consensus(page, extent(before) + (-1, -1, 1, 1), models)
    right = consensus(page, extent(after) + (-1.3, -1.5, 1.3, 1.5), models)
    if not left or not re.fullmatch(r"\(\d{1,2}\)", left[0]) or not right:
        return
    suffix = right[0]
    if not (
        suffix.startswith("=")
        and "()" in suffix
        and suffix.count("(") == suffix.count(")")
        and re.fullmatch(r"[0-9%=:×÷+.\-()一-鿿。]+", suffix)
    ):
        return
    # Verify the number of printed equals signs from pairs of short horizontal strokes.
    bars = [a for a in after if 0.56 * em < a.width < 1.4 * em and a.height < 0.23 * em]
    equals = sum(
        abs(a.x0 - b.x0) < 0.17 * em
        and abs(a.width - b.width) < 0.17 * em
        and 0.1 * em < b.y0 - a.y0 < 0.42 * em
        for a in bars
        for b in bars
    )
    if equals != suffix.count("="):
        return
    blank = "(　　)"
    parts = [
        dict(text=left[0]),
        dict(text=blank + lower[0], expr=f"[{blank}/{lower[0]}]"),
        dict(text=suffix.replace("()", blank)),
    ]
    return parts, min(upper[1], lower[1], left[1], right[1])


def recover_sparse_blanks(page, spans, layout, models, issues):
    for item in layout:
        if item["type"] != "text" or item["score"] < 0.8:
            continue
        r = fitz.Rect(item["box"])
        if not 5 < r.width / max(1, r.height) < 38 or r.height > 65:
            continue
        hit = [s for s in spans if inside(s, r) or overlap(s["box"], r) > 0.2]
        if len(hit) != 1:
            continue
        s = hit[0]
        if (
            s["source"] != "ocr"
            or s.get("expr")
            or s.get("parts")
            or not re.fullmatch(r"\d{1,3}", s["text"])
        ):
            continue
        if not any(
            d["type"] in ("inline_formula", "display_formula")
            and d["score"] > 0.68
            and overlap(r, d["box"]) > 0.4
            for d in layout
        ):
            continue
        answer = recover_blank(page, r, s, models)
        if not answer:
            issues.append(
                dict(code="coverage_uncertain", page=page.number + 1, box=rounded(r))
            )
            continue
        parts, score = answer
        height = fitz.Rect(s["box"]).height
        s.update(
            initial=[s.copy()],
            method="answer_line",
            parts=parts,
            text="".join(t["text"] for t in parts),
            box=rounded(r),
            confidence=score,
            size=round(height, 2),
            y=round((r.y0 + r.y1) / 2 + height * 0.34, 2),
        )
        issues.append(dict(page=page.number + 1, code="recovered_line", box=s["box"]))

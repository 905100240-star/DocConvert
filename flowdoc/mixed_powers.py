"""Separate conditions with repeated exponents from the surrounding Chinese text."""

import re
import unicodedata

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_context import line_region
from .parse import union
from .quality import math_symbols
from .scan_math_regions import components, extent
from .worked_math import decode_row, rec_line


def same_glyph(page, a, b):
    if any(
        abs(v - u) > 0.14 * max(v, u)
        for v, u in [(a.width, b.width), (a.height, b.height)]
    ):
        return False

    def patch(rect):
        crop = raster(page, rect, 6)
        return cv2.resize(
            cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY),
            (24, 16),
            interpolation=cv2.INTER_AREA,
        )

    return float(np.mean(cv2.absdiff(patch(a), patch(b)))) < 32


def paired_clauses(text):
    """Split two mathematical clauses only where CJK script boundaries are explicit.

    Geometry below estimates a full-width glyph advance. An unsupported
    connector (including spaced Latin prose) stays in the original OCR line.
    """
    if not re.match(r"[（(]\d+[)）]", text):
        return
    pieces = re.split(r"([一-鿿]+)", text)
    if len(pieces) != 7:
        return
    label, lead, source, bridge, goal, tail, stop = pieces
    if not (
        re.fullmatch(r"[（(]\d+[)）]", label)
        and re.fullmatch(r"[.。？?]?", stop)
        and source.endswith((",", "，"))
        and goal
    ):
        return
    prefix = label + lead
    if source[0] in ":：":
        prefix += source[0]
        source = source[1:]
    if not source or "=" not in source or "=" in goal:
        return
    return prefix, source[:-1], source[-1] + bridge, goal, tail + stop


def split_powers(page, s, models):
    """Use measured glyphs to verify a detached script the decoder may omit."""
    txt = s["text"].strip()
    matched = paired_clauses(txt)
    if not matched:
        return
    prefix, cond, link, goal, end = matched
    if prefix.endswith((":", "：")):
        return
    if (
        cond.count("=") < 2
        or not re.search("[a-zα-ω]", cond)
        or not re.search("[)）]", goal)
    ):
        return
    r = fitz.Rect(s["box"])
    if not line_region(page, r) or r.width < 10 * r.height:
        return
    boxes = sorted(
        components(page, r + (-1, -r.height * 0.34, 1, 1)), key=lambda t: t.x0
    )
    if len(boxes) < 18 or not 0.65 * r.height < boxes[0].height < 1.3 * r.height:
        return
    em = boxes[0].height
    lead = next(
        (v for v in boxes[2:5] if v.height > 0.83 * em and v.width < 0.36 * em), None
    )
    if not lead:
        return
    # The last low comma before the Chinese connective marks the end of the givens.
    start = lead.x1 + len(re.findall("[一-鿿]", prefix)) * em * 0.95
    commas = [
        v
        for v in boxes
        if v.y0 > r.y0 + 0.64 * r.height
        and v.width < 0.24 * em
        and v.height < 0.34 * em
        and start < v.x1 < r.x1 - 5 * em
    ]
    if len(commas) != len(re.findall("[,，]", cond)) + 1:
        return
    pivot = commas[-1]
    if len(commas) < 2:
        return
    left = [v for v in boxes if start <= (v.x0 + v.x1) / 2 < pivot.x0]
    middle = next(
        (
            v
            for v in boxes
            if v.x0 > pivot.x1 and v.height > em * 0.66 and v.width > em * 0.53
        ),
        None,
    )
    if not middle or len(left) < 8:
        return
    stop = (
        r.x1
        - len(re.findall("[一-鿿]", end)) * em
        - (em * 0.30 if end[-1] in ".。？?" else 0)
    )
    right = [
        v
        for v in boxes
        if middle.x1 + em * (len(link) - 2) < v.x0 and (v.x0 + v.x1) / 2 < stop
    ]
    if (
        len(right) < 4
        or right[-1].y1 > r.y0 + 0.30 * r.height
        or right[-1].x0 <= right[-2].x1
    ):
        return
    tail = right.pop()
    if not 0.16 * em < tail.height < 0.55 * em:
        return
    ranges = [start] + [v.x1 for v in commas[:-1]]
    for a, b in zip(ranges, commas):
        elevated = [
            v
            for v in left
            if a <= v.x0 < b.x0
            and v.y1 < r.y0 + 0.52 * r.height
            and v.height > 0.18 * em
        ]
        if not elevated or not same_glyph(page, elevated[0], tail):
            return

    def read(group):
        val = decode_row(models, raster(page, extent(group), 5), "", 0, "", "")
        if val and val[1] >= 0.93:
            return val[0]

    lhs = read(left)
    if (
        not lhs
        or lhs.count("=") != cond.count("=")
        or lhs.count(",") != len(commas) - 1
    ):
        return
    exps = [re.match(r"[A-Za-z]\^\{([a-zA-Z])\}=", item) for item in lhs.split(",")]
    if not all(exps) or len({m[1] for m in exps}) != 1:
        return
    rhs = read(right)
    if not rhs or not (rhs.startswith("(") and rhs.endswith(")")):
        return
    rhs += "^{" + exps[0][1] + "}"
    for raw, val in ((cond, lhs), (goal, rhs)):
        # Compatibility unit glyphs are evidence for measurements, not powers.
        if any(unicodedata.decomposition(c).startswith("<square>") for c in raw):
            return
        digits = re.sub(r"\D", "", unicodedata.normalize("NFKC", raw))
        if not digits or digits != re.sub(r"\D", "", val):
            return
    return [
        dict(text=prefix),
        dict(text=math_symbols(lhs), expr=lhs),
        dict(text=link),
        dict(text=math_symbols(rhs), expr=rhs),
        dict(text=end),
    ]


def variable_powers(page, s, models):
    """Verify an exponent variable using both prose and multiple glyphs on this line."""
    match = re.fullmatch(
        r"([（(]\d{1,2}[)）][一-鿿]+([a-z])[一-鿿]+[,，][一-鿿])"
        r"([a-z][^一-鿿=]{1,6}=\d+)([,，][一-鿿])"
        r"([（(][^一-鿿=]{5,48})([一-鿿]+[.。？?，,]?)",
        s["text"].strip(),
    )
    if not match:
        return
    pre, variable, cond, link, goal, end = match.groups()
    r = fitz.Rect(s["box"])
    em = r.height
    if not line_region(page, r) or r.width < 12 * em:
        return
    ink = sorted(components(page, r + (-1, -em * 0.34, 1, 1)), key=lambda b: b.x0)
    # Anchor on a single equality sign surrounded by full-height CJK glyphs.
    bars = [b for b in ink if 0.33 * em < b.width < 0.78 * em and b.height < 0.09 * em]
    equal = [
        a
        for a, b in zip(bars, bars[1:])
        if abs(a.x0 - b.x0) < 0.08 * em
        and abs(a.width - b.width) < 0.08 * em
        and 0.08 * em < abs(a.y0 - b.y0) < 0.28 * em
    ]
    if len(equal) != 1:
        return
    pivot = equal[0].x0
    full = [v for v in ink if v.height > 0.63 * em and v.width > 0.59 * em]
    if not any(v.x1 < pivot for v in full) or not any(v.x0 > pivot for v in full):
        return
    before = max(v.x1 for v in full if v.x1 < pivot)
    middle = next(v for v in full if v.x0 > pivot)
    left = [
        v
        for v in ink
        if before < (v.x0 + v.x1) / 2 < middle.x0 - 0.15 * em and v.y0 < r.y0 + 0.6 * em
    ]
    stop = (
        r.x1
        - len(re.findall("[一-鿿]", end)) * 0.84 * em
        - (0.26 * em if end[-1] in "。.,，？?" else 0)
    )
    right = [v for v in ink if middle.x1 < (v.x0 + v.x1) / 2 < stop]
    raised = [
        v
        for v in left
        if v.x1 < pivot and v.y1 < r.y0 + 0.55 * em and v.height > 0.16 * em
    ]
    if (
        len(raised) != 2
        or len(right) < 6
        or not any(
            v.y1 < r.y0 + 0.55 * em and same_glyph(page, raised[-1], v) for v in right
        )
    ):
        return
    answers = []
    for z in (5, 6):
        image = raster(page, extent(right), z)
        if z == 6:
            image = np.repeat(image.min(axis=2)[:, :, None], 3, axis=2)
        value = decode_row(models, image, "", 0, "", "")
        if not value or value[1] < 0.94:
            return
        answers.append(value[0])
    rhs = answers[0]
    if answers[1] != rhs or len(re.findall(r"\^\{\d*" + variable + r"\}", rhs)) < 2:
        return
    # Preserve all baseline digits in the OCR result.
    raw = iter(re.findall("[0-9]", goal))
    baseline = re.findall("[0-9]", re.sub(r"\^\{[^}]+\}", "", rhs))
    if not baseline or any(digit not in raw for digit in baseline):
        return
    val = decode_row(models, raster(page, extent(left), 5), "", 0, "", "")
    if not val or val[1] < 0.92:
        return
    parts = re.fullmatch(r"([a-z])\^\{(\d)([a-z])\}=(\d+)", val[0])
    if (
        not parts
        or parts[1] != cond[0]
        or parts[3] != variable
        or parts[4] != cond.split("=")[1]
    ):
        return
    lhs = val[0]
    return [
        dict(text=pre),
        dict(text=math_symbols(lhs), expr=lhs),
        dict(text=link),
        dict(text=math_symbols(rhs), expr=rhs),
        dict(text=end),
    ]


def condition_pair(page, items, models):
    """Locate two givens and a following expression on a single Chinese prose line."""
    text = "".join(s["text"] for s in items).strip()
    matched = paired_clauses(text)
    if not matched:
        return
    pre, givens, link, target, end = matched
    if len(link) != 2 or not end[-1].isalpha():
        # This detector measures a single wide anchor glyph.
        return
    if (
        givens.count("=") != 2
        or not re.search("[+-]", target)
        or not re.search("[a-z]", target)
    ):
        return
    r = fitz.Rect(union(items))
    em = r.height
    if not line_region(page, r) or not 11 * em < r.width < 41 * em:
        return
    ink = sorted(
        components(page, r + (-0.5, -0.35 * em, 0.5, 0.35 * em)), key=lambda v: v.x0
    )
    wide = [v for v in ink if v.width > 0.57 * em and v.height > 0.65 * em]
    if len(wide) < 3:
        return
    cut = r.x1 - len(end) * 0.86 * em
    mid = [v for v in wide if r.x0 + 0.35 * r.width < v.x0 < cut - 1.6 * em]
    if len(mid) != 1:
        return
    anchor = mid[0]
    before = [v for v in wide if v.x1 < anchor.x0 and v.x0 < r.x0 + 0.32 * r.width]
    if not before:
        return
    start = before[-1].x1 + (0.74 * em if pre.endswith((":", "：")) else 0)
    left = [v for v in ink if start < (v.x0 + v.x1) / 2 < anchor.x0 - 0.26 * em]
    right = [v for v in ink if anchor.x1 < (v.x0 + v.x1) / 2 < cut]
    if len(left) < 8 or len(right) < 4:
        return
    comma = left.pop()
    if not (comma.y0 > r.y0 + 0.60 * em and max(comma.width, comma.height) < 0.24 * em):
        return

    def read(boxes):
        rect = extent(boxes)
        for z in (6, 5):
            im = raster(page, rect, z)
            if z == 6:
                im = np.repeat(im.min(axis=2)[:, :, None], 3, axis=2)
            val = decode_row(models, im, "", 0, "", "")
            if val and val[1] > 0.93:
                return val[0]

    # If the source really is baseline text, require independent line readings
    # on both sides of the separator. Do not invent superscripts from semantics.
    plain = givens.replace("，", ",")
    if re.fullmatch(r"[0-9a-z+-]+=\d+,[0-9a-z+-]+=\d+", plain):
        gaps = sorted(
            [(v.x0 - max(b.x1 for b in left[:i]), i) for i, v in enumerate(left) if i]
        )
        i = gaps[-1][1]
        if gaps[-1][0] < 0.32 * em or i < 4 or len(left) - i < 3:
            return
        a, b = left[: i - 1], left[i:]
        for group, want in zip([a, b], plain.split(",")):
            out, q = rec_line(page, extent(group), models)
            if out != want or q < 0.97:
                return
        lhs = plain
    else:
        lhs = read(left)
        if not lhs or lhs.count("=") != 2 or lhs.count(",") != 1:
            return
        # Retain digits in the OCR including superscripts. A fraction missed
        # entirely can be accepted only where a real stack is visible.
        known = unicodedata.normalize("NFKC", plain)
        if known.endswith(("-", "+")) and "/" in lhs:
            from .scan_math_regions import stacks

            if not stacks(left, extent(left)):
                return
            known_lhs = lhs.split("/")[0].rsplit("[", 1)[0]
        else:
            known_lhs = lhs
        if known != math_symbols(known_lhs):
            return
    rhs = read(right)
    if not rhs:
        return
    if "*" in target:
        reread, q = rec_line(page, extent(right), models)
        if q < 0.92 or unicodedata.normalize("NFKC", reread) != math_symbols(rhs):
            return
        if target != re.sub(r"\^\{[^}]+\}", "*", rhs):
            return
    elif target != rhs:
        return
    return [
        dict(text=pre),
        dict(text=math_symbols(lhs), expr=lhs),
        dict(text=link),
        dict(text=math_symbols(rhs), expr=rhs),
        dict(text=end),
    ]


def recover_powers(page, spans, models, issues):
    for s in spans:
        if s["source"] != "ocr" or s.get("expr") or "=" not in s["text"]:
            continue
        parts = split_powers(page, s, models) or variable_powers(page, s, models)
        if parts:
            s.update(
                text="".join(t["text"] for t in parts),
                parts=parts,
                initial=[s.copy()],
                method="mixed_powers",
            )
            issues.append(
                dict(page=page.number + 1, code="exercise_review", box=s["box"])
            )
    for s in list(spans):
        if (
            s not in spans
            or s["source"] != "ocr"
            or s.get("expr")
            or s.get("parts")
            or s["text"].count("=") != 2
            or not re.match(r"^[（(]\d{1,2}[)）]", s["text"])
        ):
            continue
        items = [s]
        if s["text"].endswith(("+", "-")):
            neighbors = [
                v
                for v in spans
                if v["source"] == "ocr"
                and not v.get("expr")
                and 0 < v["box"][0] - s["box"][2] < s["size"] * 1.8
                and abs(v["y"] - s["y"]) < s["size"] * 0.32
                and v["text"].startswith((",", "，"))
            ]
            if len(neighbors) != 1:
                continue
            items += neighbors
            if any(
                v not in items
                and s["box"][2] < sum(v["box"][::2]) / 2 < items[1]["box"][0]
                and abs(v["y"] - s["y"]) < s["size"]
                for v in spans
            ):
                continue
        parts = condition_pair(page, items, models)
        if not parts:
            continue
        if len(items) > 1:
            spans.remove(items[1])
        s.update(
            text="".join(t["text"] for t in parts),
            parts=parts,
            box=union(items),
            initial=[v.copy() for v in items],
            method="mixed_powers",
        )
        issues.append(dict(page=page.number + 1, code="exercise_review", box=s["box"]))

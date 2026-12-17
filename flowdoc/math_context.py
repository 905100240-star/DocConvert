"""Geometry and admission checks shared by the two optional scan recognizers."""

import math
import re
import unicodedata
from statistics import median
from string import ascii_letters

import pymupdf as fitz

from .inference import raster
from .parse import rounded
from .scan_math_regions import components


def linear(t):
    t = unicodedata.normalize("NFKC", t)
    return "".join(t.split()).translate(str.maketrans("−—﹣", "---")).rstrip(".;。；")


LABEL = re.compile(r"^\(\d{1,2}\)")
# Network inputs are pixels. These are sampling budgets, never PDF units.
# 48 pixels matches the text recognizer input height. Extra samples preserve
# small scripts. 64 pixels is the UniRec encoder grid step.
LINE_PX = 48
GRID_PX = 64
DETAIL_PX = 2 * LINE_PX
MARGIN = 1 / 8  # reserve a stroke on either side of the local glyph box
MAX_ASPECT = 100  # LocalVL.patches aspect limit
INK_PIXELS = 4_000_000  # same allocation limit as components()


def prose(text):
    """Do not fold non-Latin script or words into our limited algebra grammar."""
    return bool(re.search(r"[a-zA-Z]{3}", text)) or any(
        c.isalpha() and c not in ascii_letters
        for c in unicodedata.normalize("NFKC", text)
    )


def line_region(page, b):
    """A single horizontal line, inside the page, within recognizer limits."""
    return (
        not b.is_empty
        and page.rect.contains(b)
        and 3 <= b.width / b.height <= MAX_ASPECT
    )


def algebra_signal(text):
    """Candidate selection only. No edits are authorized by this predicate."""
    t = unicodedata.normalize("NFC", text)
    # NFKC would turn an area unit into an apparent squared variable.
    if any(unicodedata.decomposition(c).startswith("<square>") for c in t):
        return False
    flat = linear(t)
    tag = LABEL.match(flat)
    if not tag:
        return False
    # Keep spaces when detecting words so an English connector does not
    # become part of a variable. Long identifiers are not algebra evidence.
    words = unicodedata.normalize("NFKC", t).translate(str.maketrans("−—﹣", "---"))
    names = re.findall(r"[a-zA-Z]+", words)
    if not any(len(w) <= 2 for w in names):
        return False
    body = flat[tag.end() :]
    if not re.search(r"[=+×÷·-]", body):
        return False
    if "÷" in body or re.search(r"[²³⁴⁵⁶⁷⁸⁹⁰¹]", t):
        return True
    # Suspected flattened or damaged scripts need a second decoder.
    # Admit repeated assignments (even when a fraction is missing); a single
    # assignment must have another compound expression or script evidence.
    # Ordinary identifiers and measurements remain untouched.
    assignments = re.findall(r"[a-zA-Z0-9)]\s*=", words)
    if body.count("=") >= 2:
        return len(assignments) >= 2
    possible_script = re.search(r"[a-zA-Z)][0-9*＊°]|[0-9][a-zA-Z]", words)
    operators = re.findall(r"[+×·-]", body)
    if assignments and operators and possible_script:
        return True
    return bool(len(operators) >= 2 and possible_script and re.search(r"[()·×]", body))


def expand(box, em, margin=MARGIN):
    d = em * margin
    return fitz.Rect(box) + (-d, -d, d, d)


def sample(page, box, *, em=None, margin=MARGIN, pixels=LINE_PX):
    """Fix the number of samples per local glyph, independent of PDF zoom."""
    box = fitz.Rect(box)
    unit = box.height if em is None else em
    if box.is_empty or unit <= 0:
        raise ValueError("Empty scan region")
    clip = expand(box, unit, margin) & page.rect
    if clip.is_empty:
        raise ValueError("Scan region outside page")
    zoom = min(pixels / unit, math.sqrt(INK_PIXELS / clip.get_area()))
    return raster(page, clip, zoom)


def ink(page, box, em, *, pixels=DETAIL_PX):
    if box.is_empty or em <= 0:
        return []
    z = min(pixels / em, math.sqrt((INK_PIXELS - 1) / box.get_area()))
    # Avoid interpreting the topology of glyphs with fewer than eight
    # samples in height (the pair of dots and a bar need distinct rows).
    if z * em < 8:
        return []
    return components(page, box, z, dark=True, unit=em)


def body_size(spans):
    sizes = [
        s.get("size") or s["box"][3] - s["box"][1]
        for s in spans
        if s["source"] == "ocr" and not s.get("vertical") and s["text"].strip()
    ]
    return median([v for v in sizes if v > 0] or [0])


def protected(layout):
    return [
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
            "vertical_text",
            "figure_title",
            "header",
            "footer",
        )
    ]


def divided(page, box):
    """Count a short horizontal stroke with centered, separate dots on both sides."""
    strokes = ink(page, expand(box, box.height), box.height)
    bars = []
    for bar in strokes:
        w = bar.width
        if not 0.28 * box.height < w < 0.82 * box.height or w < 4 * bar.height:
            continue
        dx = (bar.x0 + bar.x1) / 2
        dy = (bar.y0 + bar.y1) / 2
        points = [
            (c.y0 + c.y1) / 2 - dy
            for c in strokes
            if 0.10 * w < c.width < 0.4 * w
            and 0.10 * w < c.height < 0.4 * w
            and abs((c.x0 + c.x1) / 2 - dx) < 0.14 * w
        ]
        if (
            sum(0.16 * w < y < 0.51 * w for y in points) == 1
            and sum(-0.51 * w < y < -0.16 * w for y in points) == 1
        ):
            bars.append(rounded(bar))
    return bars

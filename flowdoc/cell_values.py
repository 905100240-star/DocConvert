"""Conservative, offline checks for isolated OCR values in detected tables.

Neighbours can refuse an edit. Their contents are never used as a reading.
Cell ink and the original OCR rectangle are rendered independently; repeated
views of the same recognizer are a stability check, not independent votes.
"""

import re

import cv2
import numpy as np

from .inference import raster
from .parse import overlap
from .scan import line

# Use the prose retry band for new readings. Preserve the existing, narrower
# rec6 + MFR direction check separately, with a rotated-image control.
CELL_SCALE = 5
LOW = 0.80
PEER = 0.90
STRONG = 0.98
DECIMAL = ".．٫"
QUOTES = "'＇‘’ʼ"


def _letter(text):
    return (
        len(text) == 1
        and text.isalpha()
        and not text.isnumeric()
        and text.lower() != text.upper()
    )


def _unsigned(text):
    return text.isdecimal() and (len(text) == 1 or int(text[0]) != 0)


def _parts(text, separators):
    """Exclude thousands groups, leading zero IDs, signs, units and scripts."""
    marks = [i for i, ch in enumerate(text) if ch in separators]
    if len(marks) == 1:
        k = marks[0]
        tail = text[k + 1 :]
        if _unsigned(text[:k]) and tail.isdecimal() and len(tail) < 3:
            return k, text[k], len(tail)


def _plain(item):
    return not any(
        item.get(key) for key in ("vertical", "expr", "latex", "initial", "scripts")
    ) and not any(c in item["text"] for c in "\n\r\t")


def _digits(text):
    """Compare decimal alphabets without folding scripts or changing text."""
    return {ord(ch) - int(ch) for ch in text if ch.isdecimal()}


def _context(topo, buckets, n, old):
    """Require adjacent, unambiguous body values in the untouched input."""
    i, j, end, stop = topo[n]
    if stop - j != 1 or not i:  # no preceding row, possibly a heading
        return
    neighbours = {}
    for (a, b, u, v), (_, group) in zip(topo, buckets):
        if (
            b == j
            and a != i
            and _letter(old)
            and any(_letter(s["text"].strip()) for s in group)
        ):
            # Alternating letter and number labels are not a numeric series.
            return
        if len(group) != 1 or v - b != 1:
            continue
        s = group[0]
        if not _plain(s) or s.get("confidence", 0) < PEER:
            continue
        if b == j and u - a == end - i and (u == i or a == end):
            key = "above" if u == i else "below"
        elif (a, u) == (i, end) and (v == j or b == stop):
            key = "side"
        else:
            continue
        neighbours[key] = s["text"].strip()
    if old.isdecimal():
        # Direction errors in a single digit need a numeric matrix, including
        # another row with a different field width. Avoid runs of serial IDs.
        if (
            len(old) == 1
            and _unsigned(neighbours.get("side", ""))
            and any(
                len(neighbours.get(k, "")) > 1 and _unsigned(neighbours[k])
                for k in ("above", "below")
            )
        ):
            return _digits(old), None
        return
    peers = [neighbours.get(k, "") for k in ("above", "below")]
    alphabet = _digits(old + "".join(peers))
    if len(alphabet) != 1:
        return
    if _letter(old):
        if all(len(t) == 1 and t.isdecimal() for t in peers):
            return alphabet, None
        return
    mark = _parts(old, QUOTES)
    if not mark or len(old) > 15:
        return
    patterns = [_parts(t, DECIMAL) for t in peers]
    if (
        all(p and p[2] == mark[2] for p in patterns)
        and patterns[0][1] == patterns[1][1]
    ):
        return alphabet, (mark[0], patterns[0][1], mark[2])


def _stem(mask):
    """A nearly vertical stem with only terminal serifs is ambiguous.

    Digit and letter recognizers can share the same bias on an isolated
    upright. Require a bend or a substantial cross stroke in the central
    half of the ink, outside the cap and foot.
    """
    h, w = mask.shape
    mid = mask[h // 4 : h - h // 4]
    return w < h / 4 or (
        mid.mean(axis=0).max() >= 0.8 and mid.mean(axis=1).max() < 2 / 3
    )


def _matches(mask, value):
    """Horizontal runs must account for every glyph, including the low dot."""
    h = len(mask)
    # Tolerate stroke breaks, not an empty line between stacked fields.
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 2 or np.diff(rows).max() - 1 > h * 0.12:
        return False
    x = np.flatnonzero(mask.any(axis=0))
    runs = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1)
    if len(runs) != len(value):
        return False
    for char, cols in zip(value, runs):
        ys = np.flatnonzero(mask[:, cols].any(axis=1))
        height = ys[-1] - ys[0] + 1
        if char in DECIMAL:
            if not (
                ys[0] >= 0.60 * h
                and 0.5 * height <= len(cols) <= 1.6 * height
                and len(cols) < 0.40 * h
                and cv2.connectedComponents(mask[:, cols])[0] == 2
            ):
                return False
        elif height < 0.70 * h or not 0.12 * h <= len(cols) <= h:
            return False
    return True


def _reading(page, models, ocr, item, ink, context):
    old = item["text"].strip()
    alphabet, separator = context
    box = item["box"]
    height = box[3] - box[1]
    if height <= 0 or box[2] - box[0] > height * (len(old) + 2):
        return None, "extent_conflict"
    scale = 64 / height
    local = raster(page, box, scale)
    pairs = []
    first = primary = extent = None
    for image, margin in ((ink, 0.14), (local, 0.25)):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        x, y, w, h = cv2.boundingRect(mask)
        if not h:
            return None, "no_ink"
        if _letter(old) and _stem(mask[y : y + h, x : x + w]):
            return None, "ambiguous_stem"
        # A clipped OCR box or an extra item in the cell invalidates both.
        if extent is not None and (
            min(x, y, gray.shape[0] - y - h, gray.shape[1] - x - w) <= 0
            or not np.allclose((w / scale, h / scale), extent, rtol=0.15)
        ):
            return None, "extent_conflict"
        extent = (w / CELL_SCALE, h / CELL_SCALE)
        pad = max(1, round(h * margin))
        crop = cv2.copyMakeBorder(
            gray[y : y + h, x : x + w],
            pad,
            pad,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        proposal, a = models.recognize(rgb)
        if proposal == old:
            return None, "uncertain_original"
        if not STRONG <= a <= 1 or len(proposal) != len(old):
            return None, "weak_reading"
        if _digits(proposal) != alphabet:
            return None, "ambiguous_symbol"
        if _parts(proposal, DECIMAL) != separator:
            return None, "separator_conflict"
        if not _matches(mask[y : y + h, x : x + w], proposal):
            return None, "glyph_conflict"
        other, b = line(ocr, crop)
        if (
            other != proposal
            or not STRONG <= b <= 1
            or min(a, b) <= item["confidence"]
            or (pairs and proposal != first)
        ):
            return None, "model_conflict"
        if not pairs:
            first, primary = proposal, rgb
        pairs.append([float(a), round(float(b), 5)])
    proof = {"cell_scores": pairs, "method": "rec6+rapid"}
    if old.isdecimal():
        # Never let a new reading undo an existing, well-formed integer
        # unless the old direction error can be reproduced from this ink.
        turned, score = models.recognize(cv2.rotate(rgb, cv2.ROTATE_180))
        if turned != old or score < STRONG or pairs[0][0] <= 0.996:
            return None, "direction_conflict"
        margin = max(2, round(ink.shape[0] * 0.06))
        confirm = cv2.copyMakeBorder(
            primary,
            margin,
            margin,
            margin,
            margin,
            cv2.BORDER_CONSTANT,
            value=(255,) * 3,
        )
        tex, prob = models.formula(confirm)
        if (
            prob <= 0.84
            or re.sub(r"\\(?:bf|mathrm|mathbf)|[{}^\s]", "", tex) != proposal
        ):
            return None, "formula_conflict"
        proof.update(method="rec6+mfr+rapid", confirmation=tex, direction_score=score)
    return dict(text=proposal, confidence=min(map(min, pairs)), **proof), "confirmed"


def value_checks(page, models, ocr, topo, buckets, issues, *, crop_ink, enabled):
    """Return decisions by cell index, with explicit abstention on fragile input."""
    decisions = {}
    for n, ((i, j, end, stop), (box, group)) in enumerate(zip(topo, buckets)):
        if not group or any(s["source"] != "ocr" for s in group):
            continue
        low = any(
            s.get("confidence", 1) < LOW
            and (_letter(s["text"].strip()) or any(c.isnumeric() for c in s["text"]))
            for s in group
        )
        item = group[0]
        old = item["text"].strip()
        turn = len(old) == 1 and old.isdecimal() and item.get("confidence", 1) <= 0.995
        if not low and not turn:
            continue
        result = None
        if len(group) != 1 or not _plain(item):
            reason = "complex_cell"
        elif not enabled or ocr is None:
            reason = "no_reread"
        elif overlap(item["box"], box) < 0.98 or not (
            context := _context(topo, buckets, n, old)
        ):
            reason = "unverified_context"
        else:
            ink, _, bar, dash = crop_ink(page, box)
            if bar:
                reason = "possible_formula"
            elif ink is None or dash:
                reason = "no_ink"
            else:
                result, reason = _reading(page, models, ocr, item, ink, context)
        if not low and result is None:
            continue
        decisions[n] = result
        issues.append(
            {
                "code": "cell_value_consensus" if result else "cell_value_review",
                "page": page.number + 1,
                "box": box,
                "row": i,
                "column": j,
                "ids": [s["id"] for s in group],
                "reason": reason,
            }
        )
    return decisions

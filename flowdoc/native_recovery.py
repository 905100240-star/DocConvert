"""Offline recovery of undecodable native text and unrepresented raster rows.

Line OCR is a proposal, never an instruction to rewrite a reliable PDF mapping.
Only use geometry and actual ink to decide where to spend the extra CPU budget.
"""

import unicodedata as ud
from collections import defaultdict

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import inside, overlap, rounded

UNKNOWN = "\ufffd"
GRAPHICS = {"image", "chart", "seal", "header_image", "footer_image"}
TEXT = {
    "abstract",
    "text",
    "table",
    "reference_content",
    "doc_title",
    "paragraph_title",
    "header",
    "footer",
    "footnote",
}
# Limit per-page work on broken embedded fonts. The line model resizes to
# height 48 and caps its input at 2400 pixels. Leave room for crop margins.
MAX_ASPECT = 2400 / 48 - 1
MAX_LINES = 32
MIN_SCORE = 0.92  # same minimum as the prose recognition pass


def broken_runs(page, targets):
    """Locate the exact printed glyphs. No lookup by font name or filename."""
    by_box = defaultdict(list)
    for run in page.get_texttrace():
        if run["type"] != 0 or not run["chars"]:
            continue
        chars = run["chars"]
        bounds = tuple(
            rounded(
                (
                    min(c[3][0] for c in chars),
                    min(c[3][1] for c in chars),
                    max(c[3][2] for c in chars),
                    max(c[3][3] for c in chars),
                )
            )
        )
        if bounds not in targets:
            continue
        by_box[bounds].append(chars)
    return by_box


def glyph_evidence(image, rect, chars):
    """Align nonblank glyph boxes with the ink in the actual line."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _h, w = mask.shape
    if mask.mean() > 0.5:
        return []
    out = []
    for _, _, _, box in chars:
        x, _y, u, _v = fitz.Rect(box)
        # Trim bearings to avoid counting antialiasing from the adjacent glyph.
        a = max(0, round((x + (u - x) * 0.08 - rect.x0) * w / rect.width))
        b = min(w, round((u - (u - x) * 0.08 - rect.x0) * w / rect.width))
        if b <= a or not mask[:, a:b].any():
            out.append(False)
            continue
        out.append(True)
    return out


def verify_line(page, models, rect, raw, chars):
    """Only isolated, independently supported glyphs may contradict a broken map."""
    if not chars or len(raw) != len(chars):
        return None, "ambiguous_glyphs"
    if any(ord(c) != src and c != UNKNOWN for c, (src, *_) in zip(raw, chars)):
        return None, "ambiguous_glyphs"
    views = []
    for pixels, fraction in ((64, 0), (48, 1 / 8)):
        delta = rect.height * fraction
        box = (rect + (-delta, -delta, delta, delta)) & page.rect
        image = raster(page, box, pixels / rect.height)
        if fraction == 0:
            ink = glyph_evidence(image, rect, chars)
        value, score = models.recognize(image)
        views.append((ud.normalize("NFC", value.strip()), score))
    (value, q), (other, r) = views
    if not value or value != other or min(q, r) < MIN_SCORE:
        return None, "unstable_line"
    if any(ud.category(c)[0] == "C" or c == UNKNOWN for c in value):
        return None, "invalid_unicode"
    letters = "".join(value.split())
    if not ink or sum(ink) != len(letters) or not any(c.isalpha() for c in letters):
        return None, "glyph_count"
    # Invalid Unicode maps can give different printed glyphs the very same
    # scalar. This evidence must come from a single PDF text run.
    glyphs = defaultdict(set)
    for c, (_, gid, _, _) in zip(raw, chars):
        if gid > 0 and c != UNKNOWN:
            glyphs[c].add(gid)
    contradictory = any(len(gids) > 1 for gids in glyphs.values())
    if any(
        not painted and not c.isspace() and c != UNKNOWN for c, painted in zip(raw, ink)
    ):
        return None, "missing_ink"
    live = [(c, g) for c, g, painted in zip(raw, chars, ink) if painted]
    checks = []
    for j, ((c, g), new) in enumerate(zip(live, letters)):
        if c == new:
            continue
        # No new numeric values, signs, currencies or scripts by inference.
        if new.isdecimal() or ud.category(new) in ("Sc", "Sm", "Pd", "No", "Nl"):
            return None, "value_conflict"
        if c == UNKNOWN:
            continue
        numeric = c.isnumeric()
        if (
            not contradictory
            or not new.isalpha()
            or ud.category(c) in ("Sc", "Sm", "Pd")
        ):
            return None, "source_conflict"
        if numeric and (
            not c.isdecimal()
            or any(live[k][0] != UNKNOWN for k in (j - 1, j + 1) if 0 <= k < len(live))
        ):
            return None, "value_conflict"
        # A native digit cannot be dropped on a line read alone. Require
        # isolated character support, no adjacent numeric context, and no
        # single-component digit-shaped mark in this slot.
        cell = fitz.Rect(g[3]) & page.rect
        if cell.is_empty or cell.width > 2 * rect.height or len(checks) >= 8:
            return None, "unverifiable_glyph"
        patch = raster(page, cell, 64 / rect.height)
        if numeric:
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            fg = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            stats = cv2.connectedComponentsWithStats(fg)[2][1:]
            if sum(area > 0.05 * fg.sum() for area in stats[:, 4]) < 2:
                return None, "value_conflict"
        token, conf = models.recognize(patch)
        if token != new or conf < 0.98:
            return None, "glyph_conflict"
        checks.append((j, conf))
    return {
        "text": value,
        "scores": [q, r],
        "isolated": checks,
        "mapping_conflict": contradictory,
    }, None


def divider(page, item, spans):
    """A repeating private glyph can draw a thin rule in an internal gutter.

    Require a persistent stroke, a clean channel around it and ordinary content
    on both sides. An unmatched icon, bullet list or short leader remains text.
    """
    raw = item["text"]
    if not raw or ud.category(raw[0]) != "Co" or len(set(raw)) != 1:
        return
    box = fitz.Rect(item["box"])
    vertical = bool(item.get("vertical"))
    length, thickness = (box.height, box.width) if vertical else (box.width, box.height)
    unit = item["size"]
    if (
        unit <= 0
        or length < 8 * unit
        or len(raw) < 8
        or thickness > 3 * unit
        or not 0.5 * unit <= length / len(raw) <= 2 * unit
        or not page.rect.contains(box)
    ):
        return
    # Sample at a constant number of pixels per nominal glyph.
    z = min(32 / unit, 4096 / length)
    if z * unit < 12 or box.is_empty:
        return
    gray = cv2.cvtColor(raster(page, box, z), cv2.COLOR_RGB2GRAY)
    if not vertical:
        gray = gray.T
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    profile = mask.mean(axis=0)
    peak = int(profile.argmax())
    # Separate a single narrow, near-continuous rule from a row of symbols.
    stroke = max(1, round(z * unit / 8))
    radius = round(z * unit * 0.45)
    if peak < radius or peak + radius >= len(profile):
        return
    a, b = peak - stroke, peak + stroke + 1
    band = mask[:, a:b]
    if (
        min(seg.any(axis=1).mean() for seg in np.array_split(band, 4)) < 0.45
        or mask[:, peak - radius : a].any()
        or mask[:, b : peak + radius + 1].any()
        or np.count_nonzero(band.any(axis=0)) > stroke
    ):
        return
    axis = (box.x0 if vertical else box.y0) + (peak + 0.5) / z
    side = [0, 0]
    for s in spans:
        if s is item or s.get("hidden"):
            continue
        r = fitz.Rect(s["box"])
        lo, hi = (r.x0, r.x1) if vertical else (r.y0, r.y1)
        mid = (r.y0 + r.y1) / 2 if vertical else (r.x0 + r.x1) / 2
        start = box.y0 if vertical else box.x0
        if start < mid < start + length:
            if lo <= axis <= hi:
                return
            side[int(lo > axis)] += 1
    if min(side) < 2:
        return
    line = fitz.Rect(box)
    if vertical:
        line.x0, line.x1 = axis - stroke / z, axis + stroke / z
    else:
        line.y0, line.y1 = axis - stroke / z, axis + stroke / z
    return rounded(line)


def clear_resolved(issues, page, resolved):
    for warning in issues[:]:
        if (
            warning.get("code") == "ambiguous_encoding"
            and warning.get("page") == page.number + 1
        ):
            left = [k for k in warning["ids"] if k not in resolved]
            if left:
                warning["ids"] = left
            else:
                issues.remove(warning)


def recover_native(page, spans, layout, models, issues):
    """Repair only a severely unreadable, visible horizontal text run."""
    if models is None:
        return
    candidates = []
    protected = [
        d["box"]
        for d in layout
        if d["type"] in GRAPHICS | {"table", "inline_formula", "display_formula"}
        and d["score"] >= 0.5
    ]
    for item in spans[:]:
        raw = item["text"]
        if item["source"] == "pdf" and not any(inside(item, b) for b in protected):
            rule = divider(page, item, spans)
            if rule:
                issues.append(
                    {
                        "code": "decorative_rule",
                        "page": page.number + 1,
                        "id": item["id"],
                        "box": rule,
                        "original": raw,
                        "source_box": item["box"],
                        "vertical": item["vertical"],
                    }
                )
                spans.remove(item)
                continue
        if (
            item["source"] != "pdf"
            or UNKNOWN not in raw
            or item.get("vertical")
            or item.get("hidden")
        ):
            continue
        if any(inside(item, b) for b in protected):
            continue
        b = fitz.Rect(item["box"])
        if (
            raw.count(UNKNOWN) * 2 <= len(raw.strip())
            or any(ud.category(c) == "Co" for c in raw)
            or b.is_empty
            or not page.rect.contains(b)
            or not 2 <= b.width / b.height <= MAX_ASPECT
        ):
            item["native_rejection"] = "protected_or_sparse"
            continue
        candidates.append(item)
    if not candidates:
        return
    if len(candidates) > MAX_LINES:
        issues.append(
            {
                "code": "native_ocr_budget",
                "page": page.number + 1,
                "deferred": len(candidates) - MAX_LINES,
            }
        )
        candidates = candidates[:MAX_LINES]
    resolved = set()
    try:
        traces = broken_runs(page, {tuple(s["box"]) for s in candidates})
    except (RuntimeError, ValueError):
        issues.append({"code": "native_trace_failed", "page": page.number + 1})
        return
    for s in candidates:
        runs = traces[tuple(s["box"])]
        result, reason = verify_line(
            page,
            models,
            fitz.Rect(s["box"]),
            s["text"],
            runs[0] if len(runs) == 1 else None,
        )
        if reason:
            s["native_rejection"] = reason
            issues.append(
                {
                    "code": "native_ocr_conflict",
                    "page": page.number + 1,
                    "box": s["box"],
                    "reason": reason,
                }
            )
            continue
        resolved.add(s["id"])
        s["native_evidence"] = dict(original=s["text"], **result)
        s.update(text=result["text"], method="native_rec6", recovered=True)
        issues.append(
            {
                "code": "native_ocr_recovered",
                "page": page.number + 1,
                "box": s["box"],
                "id": s["id"],
            }
        )
    clear_resolved(issues, page, resolved)


def supplement_mixed(page, ocr, spans, images, layout, issues):
    """Clip to actual text proposals. Never erase a whole source image."""
    protected = [
        r["box"] for r in layout if r["type"] in GRAPHICS and r["score"] >= 0.58
    ]
    for i, region in enumerate(layout):
        if region["type"] not in TEXT or region["score"] <= 0.75:
            continue
        box = fitz.Rect(region["box"]) & page.rect
        if box.is_empty or not any(overlap(box, b) > 0.80 for b in images):
            continue
        if any(overlap(box, b) > 0.65 for b in protected):
            continue
        # Skip when the union of native line intervals accounts for nearly
        # all the height and the text stretches over most of the width.
        rows = [s for s in spans if inside(s, box)]
        intervals = sorted(
            (s["box"][1], s["box"][3])
            for s in rows
            if s["box"][2] - s["box"][0] > box.width / 2
        )
        cursor = box.y0
        gap = 0
        for y, v in intervals:
            gap = max(gap, y - cursor)
            cursor = max(cursor, v)
        if (
            intervals
            and max(gap, box.y1 - cursor) < min(v - y for y, v in intervals) / 2
        ):
            continue
        extra = []
        for s in ocr.read(page, box, f"mix{i}"):
            if s["confidence"] < 0.70 or any(inside(s, b) for b in protected):
                continue
            if any(
                max(overlap(s["box"], v["box"]), overlap(v["box"], s["box"])) > 0.29
                for v in spans
            ):
                continue
            s["mixed_region"] = rounded(box)
            spans.append(s)
            extra.append(s)
        if extra:
            issues.append(
                {
                    "page": page.number + 1,
                    "code": "mixed_ocr_review",
                    "box": rounded(box),
                    "added": len(extra),
                    "low": [s["id"] for s in extra if s["confidence"] < 0.90],
                }
            )

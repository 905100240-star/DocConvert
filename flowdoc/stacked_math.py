"""Reunite a detached OCR operand with a fraction inside a scanned expression."""

from statistics import median

import pymupdf as fitz

from .inference import raster
from .math_scan import infer_expr
from .parse import inside, overlap
from .scan_math_regions import add_expression, components, extent, stacks


def _operands(parts, box, unit):
    # Only a single unambiguous stack of connected glyphs is in scope.
    # A dot, sign, extra bar or touching component disqualifies the proposal.
    centre = (box.y0 + box.y1) / 2
    rows = [[], []]
    bars = []
    for b in parts:
        if overlap(b, box) < 0.1:
            continue
        if overlap(b, box) < 0.9:
            return
        if (
            b.height < unit * 0.11
            and b.width >= 3.3 * b.height
            and b.y0 - unit / 10 < centre < b.y1 + unit / 10
        ):
            bars.append(b)
        elif b.height >= unit * 0.18:
            rows[int((b.y0 + b.y1) / 2 > centre)].append(b)
        else:
            return
    if len(bars) != 1 or not all(rows):
        return
    top, bottom = map(extent, rows)
    if top.y1 > bars[0].y0 or bottom.y0 < bars[0].y1:
        return
    return top, bottom


def _agree(models, page, rect, expected):
    # Two recognizer crops must preserve every character, including case.
    for margin in (0, rect.height / 10):
        r = (rect + (-margin, -margin, margin, margin)) & page.rect
        text, conf = models.recognize(raster(page, r, 48 / r.height))
        if conf < 0.94 or text.strip() != expected:
            return False
    return True


def _formula(models, page, rect, scale):
    item = infer_expr(models, raster(page, rect, scale), "", observed_fractions=1)
    if item and item["confidence"] >= 0.94 and item["votes"] >= 2:
        return item


def _read(models, page, region, hit, parts, box):
    operands = _operands(parts, box, region.height)
    if not operands:
        return
    # One detached reading and one baseline. Preserve the entire baseline
    # verbatim and admit only the independently witnessed missing operand.
    detached = []
    for s in hit:
        for i, b in enumerate(operands):
            if overlap(b, s["box"]) >= 0.8 and overlap(operands[1 - i], s["box"]) < 0.1:
                detached.append((s, i))
    if len(detached) != 1:
        return
    fragment, i = detached[0]
    base = next(s for s in hit if s is not fragment)
    if fragment.get("confidence", 0) < 0.9 or base.get("confidence", 0) < 0.8:
        return
    zoom = 110 / region.height
    full = _formula(models, page, region, zoom)
    if not full:
        return
    crop = _formula(models, page, box, zoom)
    if not crop:
        return
    token = crop["expr"]
    if not (token.startswith("[") and token.endswith("]") and token.count("/") == 1):
        return
    labels = token[1:-1].split("/")
    if not all(s.isalnum() for s in labels) or fragment["text"].strip() != labels[i]:
        return
    left, sep, right = full["expr"].partition(token)
    if not sep or not (left or right) or any(c in left + right for c in "[]^_{}"):
        return
    if (left + right).split() != base["text"].split():
        return
    # Check that the visible ink on each side agrees with the insertion.
    if bool(left) != any(b.x1 <= box.x0 for b in parts):
        return
    if bool(right) != any(b.x0 >= box.x1 for b in parts):
        return
    if not all(_agree(models, page, b, label) for b, label in zip(operands, labels)):
        return
    full["fraction_evidence"] = dict(token=token, detached=i, crop_votes=crop["votes"])
    return full


def recover(page, spans, layout, models, issues):
    for d in layout:
        if d["type"] not in {"display_formula", "inline_formula"} or d["score"] < 0.6:
            continue
        r = fitz.Rect(d["box"]) & page.rect
        if r.is_empty or r.width > 6 * r.height:
            continue
        if any(
            v["type"] in {"table", "seal", "chart", "image"}
            and max(overlap(v["box"], r), overlap(r, v["box"])) > 0.1
            for v in layout
        ):
            continue
        hit = [s for s in spans if inside(s, r)]
        if len(hit) != 2 or any(
            s.get("source") != "ocr"
            or s.get("vertical")
            or any(s.get(k) for k in ("expr", "parts", "system", "lead", "latex"))
            or overlap(s["box"], r) < 0.65
            for s in hit
        ):
            continue
        if any(s not in hit and overlap(s["box"], r) > 0.15 for s in spans):
            continue
        parts = components(page, r, 96 / r.height, unit=r.height)
        bars = stacks(parts, r, tolerance=r.height / 96)
        if len(bars) != 1:
            continue
        result = _read(models, page, r, hit, parts, bars[0])
        if not result:
            continue
        em = median(s["size"] for s in spans if s.get("size", 0) > 0)
        bounds = extent([r] + [fitz.Rect(s["box"]) for s in hit])
        add_expression(page, spans, bounds, hit, result, em, "stacked_math", issues)

"""Independent source inventory and conservative isolated drawing recovery."""

import itertools
import unicodedata
from collections import Counter
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .parse import inside, overlap, rounded, union
from .embedded_evidence import embedded_evidence

_GRAPHIC = {"image", "chart", "header_image", "footer_image", "seal"}
_READING = {
    "text",
    "paragraph_title",
    "doc_title",
    "abstract",
    "reference_content",
    "table",
    "display_formula",
    "header",
    "footer",
}


def inventory(page, layout):
    """Collect before OCR or conflict resolution. Avoid retaining full-page pixmaps."""
    regions = []
    for item in page.get_image_info():
        box = fitz.Rect(item["bbox"]) & page.rect
        if not box.is_empty:
            regions.append({"role": "bitmap", "box": rounded(box)})
    for item in layout:
        if item["type"] in (_GRAPHIC | _READING) and item["score"] >= 0.6:
            regions.append({"role": item["type"], "box": rounded(item["box"])})
    return regions


def _label_matrix(labels, region):
    """Detect a matrix independently in each proposed region.

    Axis dimensions form one strip or a perimeter. A dense matrix needs
    repeated rows and interior column alignments. Test left, middle and
    right edges separately to allow descriptions and decimal columns.
    """
    if len(labels) < 6:  # at least two columns, three independent rows
        return False
    boxes = [fitz.Rect(s["box"]) for s in labels]
    em = median(b.height for b in boxes)
    if em <= 0:
        return False

    def clusters(points):
        ids = {}
        start = None
        for pos, idx in sorted(points):
            # Elements of one track agree within half a typical glyph.
            if start is None or pos - start > em / 2:
                start = pos
            ids[idx] = start
        return ids

    rows = clusters(((b.y0 + b.y1) / 2, i) for i, b in enumerate(boxes))
    if len(set(rows.values())) < 3:
        return False
    for fraction in (0, 0.5, 1):
        cols = clusters((b.x0 + fraction * b.width, i) for i, b in enumerate(boxes))
        support = {}
        for i in rows:
            support.setdefault(cols[i], set()).add(rows[i])
        pairs = {(rows[i], cols[i]) for i in rows if len(support[cols[i]]) >= 3}
        # A ladder of paired axis marks at the two outer edges can also
        # align perfectly. Require marks inside the candidate, not just
        # along its boundary.
        interior = any(
            (rows[i], cols[i]) in pairs
            and region.x0 + em < b.x0
            and b.x1 < region.x1 - em
            and region.y0 + em < b.y0
            and b.y1 < region.y1 - em
            for i, b in enumerate(boxes)
        )
        if not interior:
            continue
        counts = Counter(row for row, _ in pairs)
        dense = [n for n in counts.values() if n >= 2]
        if len(dense) >= 3 and sum(dense) * 3 >= len(labels) * 2:
            return True
    return False


def isolated_vectors(page, spans, layout):
    """Recognize independent drawings with gutters and labels on pure path pages.

    The rule never admits a scanned bitmap, native prose, a single full-sheet
    drawing, a table, or text laid out as a grid. The page must be separable
    into disjoint drawing extents *also* evident in the painted projection.
    """
    if (
        not spans
        or any(s["source"] != "ocr" or s.get("expr") for s in spans)
        or page.get_image_info()
        or any(d["type"] in _READING and d["score"] >= 0.6 for d in layout)
    ):
        return []
    proposals = sorted(
        (
            fitz.Rect(d["box"]) & page.rect
            for d in layout
            if d["type"] in ("image", "chart") and d["score"] >= 0.6
        ),
        key=lambda r: r.x0,
    )
    if len(proposals) < 2 or any(r.is_empty for r in proposals):
        return []
    for one, two in itertools.pairwise(proposals):
        if (
            two.x0 <= one.x1
            or min(one.y1, two.y1) - max(one.y0, two.y0)
            < min(one.height, two.height) / 2
        ):
            return []
    paths = page.get_cdrawings()
    if not paths:
        return []
    # Non-orthogonal strokes or curves alongside long structural strokes
    # discriminate diagrams from regular rule grids and outlined body text.
    longest = max(proposals, key=lambda b: b.get_area())
    em = median(max(s["size"], 1) for s in spans)
    structural = set()
    oblique = []
    for path in paths:
        for item in path["items"]:
            if item[0] not in ("l", "c") or item[1] not in longest:
                continue
            a, b = item[1], item[-1]
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            if max(dx, dy) >= max(3 * em, min(longest.width, longest.height) / 10):
                structural.add(dx > dy)
            if max(dx, dy) >= em and (item[0] == "c" or min(dx, dy) > max(dx, dy) / 5):
                oblique.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    # A lone diagonal divider or a slanted label cannot establish a drawing.
    if (
        len(structural) < 2
        or len(oblique) < 2
        or max(max(v) - min(v) for v in zip(*oblique)) < 3 * em
    ):
        return []
    # Bound projection memory. Whitespace, not the detector's exact box,
    # defines which paths and their dimension labels belong to a figure.
    scale = min(4, 2400 / max(page.rect.width, page.rect.height))
    px = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    mask = (
        np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width, 3).min(2) < 245
    )
    occupied = mask.any(axis=0)
    ends = [0]
    for left, right in itertools.pairwise(proposals):
        start, stop = round(left.x1 * scale), round(right.x0 * scale)
        gaps = np.flatnonzero(~occupied[start:stop]) + start
        if not gaps.size:
            return []
        gap = max(np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1), key=len)
        if len(gap) < em * scale / 3:
            return []
        ends.append(int(gap[len(gap) // 2]))
    ends.append(px.width)
    rects = []
    for l, r, region in zip(ends, ends[1:], proposals):
        part = mask[:, l:r]
        xs, ys = np.flatnonzero(part.any(axis=0)), np.flatnonzero(part.any(axis=1))
        if not xs.size:
            return []
        box = fitz.Rect(
            float(l + xs[0]) / scale,
            float(ys[0]) / scale,
            float(l + xs[-1] + 1) / scale,
            float(ys[-1] + 1) / scale,
        )
        # Keep only a tight, detector-backed subregion, not a page background.
        if min(overlap(box, region), overlap(region, box)) < 0.65:
            return []
        labels = [s for s in spans if inside(s, box)]
        if any(
            len(s["text"].strip()) > 2 * max(1, box.width / em) ** 0.5
            and s["box"][2] - s["box"][0] > box.width / 3
            for s in labels
        ):
            return []
        if sum(fitz.Rect(s["box"]).get_area() for s in labels) > box.get_area() / 5:
            return []
        if _label_matrix(labels, box):
            return []
        rects.append(rounded(box & page.rect))
    if any(sum(inside(s, r) for r in rects) != 1 for s in spans):
        return []
    return rects


def vector_panel(rects, spans):
    bounds = union([{"box": r} for r in rects])
    cells = []
    widths = []
    for index, box in enumerate(rects):
        members = [s for s in spans if inside(s, box)]
        right = rects[index + 1][0] if index + 1 < len(rects) else bounds[2]
        widths.append(right - box[0])
        cells.append(
            [
                {
                    "kind": "figure",
                    "box": box,
                    "ids": [s["id"] for s in members],
                    "alt": " ".join(s["text"] for s in members)[:1024],
                    "vector_region": True,
                    "offset": 0,
                    "graphic_gap": box[1] - bounds[1],
                }
            ]
        )
    return {
        "kind": "panel",
        "method": "vector_regions",
        "rows": [cells],
        "widths": widths,
        "ids": [s["id"] for s in spans],
        "box": bounds,
        "placed": True,
    }


def _missing_lines(ink, em, scale):
    """Collect repeated bands of unowned ink, including disconnected words.

    A typical line of lowercase letters is shorter than one nominal em.
    Require several text-like bands of significant *total* ink. Don't infer
    missing prose from a solitary rule, an icon or isolated scan speckles.
    """
    result = []
    # Discard rows without even one stroke's worth of evidence.
    active = np.flatnonzero(ink.sum(axis=1) >= max(1, em / 4))
    if not active.size:
        return result
    for band in np.split(active, np.flatnonzero(np.diff(active) > max(1, em / 6)) + 1):
        y, v = int(band[0]), int(band[-1]) + 1
        if not em / 2 <= v - y <= 2 * em:
            continue
        strip = ink[y:v]
        cols = np.flatnonzero(strip.any(axis=0))
        if cols.size < 3 * em:
            continue
        # Ignore solid rules or backgrounds and sparse dotted leaders.
        mass = int(strip.sum())
        if not 0.08 < mass / (cols.size * (v - y)) < 0.75:
            continue
        x, u = int(cols[0]), int(cols[-1]) + 1
        result.append(
            {
                "box": rounded([x / scale, y / scale, u / scale, v / scale]),
                "pixels": mass,
            }
        )
    if len(result) >= 2 and sum(i["pixels"] for i in result) >= 2 * em**2:
        return result
    return []


def _seal_status(item, figures, gray, z):
    """Check the union of actual image crops before suppressing table/text ink."""
    rect = fitz.Rect(item["box"])
    zoom = fitz.Matrix(z, z)
    roi = (rect * zoom).irect & fitz.IRect(0, 0, gray.shape[1], gray.shape[0])
    if roi.is_empty:
        return "unresolved"
    x, y, u, v = roi
    source = gray[y:v, x:u]
    mask = np.zeros(source.shape, dtype=bool)
    for b in figures:
        r = (fitz.Rect(b) * zoom).irect & roi
        if not r.is_empty:
            mask[r.y0 - y : r.y1 - y, r.x0 - x : r.x1 - x] = True
    item["figure_fraction"] = round(float(mask.mean()), 4)
    if mask.all():
        return "figure"
    # Detector boxes may include padding. Test local contrast, not seal colour.
    # Require foreground in both directions to reject a single thin rule.
    _, marks = cv2.threshold(source, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if not marks.any() or marks.all():
        return "no_distinct_ink"
    rest = (marks > 0) & ~mask
    total = int(marks.sum())
    item["uncovered_ink_fraction"] = round(float(rest.sum()) / total, 4)
    # Less than one twentieth of the foreground can be edge antialiasing.
    if rest.sum() * 20 <= total:
        return "figure"
    if any(rest.any(axis=i).sum() * 20 <= rest.shape[1 - i] for i in (0, 1)):
        return "figure" if mask.any() else "no_distinct_ink"
    item["evidence"] = "partial_graphic" if mask.any() else "missing_graphic"
    return "unresolved"


def account(page, pg, regions, issues, *, detections=()):
    """Report independently unclaimed source areas. A match is not OCR truth."""
    from .quality import page_blocks

    blocks = list(page_blocks(pg))
    figures = []
    for b in blocks:
        if b["kind"] == "figure":
            for part in b.get("clip_parts") or [b["box"]]:
                r = fitz.Rect(part) & fitz.Rect(b["box"])
                if not r.is_empty:
                    figures.append(list(r))
    figures.extend(
        r["icon"] for b in blocks for r in b.get("runs", []) if r.get("icon")
    )
    tables = [b["box"] for b in blocks if b["kind"] == "table"]
    layers = pg.get("scan_layers", [])
    owners = {sid: b["kind"] for b in blocks for sid in b.get("ids", [])}
    owners.update({k: "figure" for layer in layers for k in layer["ids"]})
    for key in ("header", "footer"):
        owners.update({sid: key for sid in pg.get(key + "_ids", [])})
    text = [
        s for s in pg["source"] if s["id"] in owners and owners[s["id"]] != "figure"
    ]
    reasons = set()
    if any(s["id"] not in owners for s in pg["source"]):
        reasons.add("unowned_text")
    if any(
        "\ufffd" in s["text"] or any(unicodedata.category(c) == "Co" for c in s["text"])
        for s in text
    ):
        reasons.add("encoding")
    rect = page.rect
    z = min(3, 1440 / max(rect.width, rect.height))
    px = page.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY, alpha=False)
    gray = np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width)
    for item in regions:
        role, box = item["role"], item["box"]
        if role == "bitmap" and overlap(page.rect, box) > 0.6:
            status = "page_layer"
        elif role == "seal":
            if any(layer["box"] == box for layer in layers):
                status = "source_stamp"
                reasons.add("stamp_review")
            else:
                status = _seal_status(item, figures, gray, z)
        elif role != "table" and any(overlap(box, r) > 0.7 for r in figures):
            status = "figure"
        elif role not in _GRAPHIC and any(overlap(box, r) > 0.7 for r in tables):
            status = "table"
        elif (
            role not in _GRAPHIC
            and role != "table"
            and any(inside(s, box) for s in text)
        ):
            status = "text_evidence"
        elif role == "text" and (proof := embedded_evidence(pg, box, text)):
            status = "embedded_text_evidence"
            item["evidence"] = proof
        else:
            status = "unresolved"
        if status == "unresolved":
            reasons.add(role)
        item["status"] = status
    # Residual foreground also catches missing drawings not proposed by layout.
    # Size and closing window are relative to typical text height.
    ink = np.uint8(gray < 210)
    orig = int(ink.sum())
    em = max(
        1,
        round(
            z
            * median(
                [s["size"] for s in text if s.get("size", 0) > 0]
                or [min(rect.width, rect.height) / 60]
            )
        ),
    )
    for box in figures + tables + [s["box"] for s in text]:
        x, y, u, v = (fitz.Rect(box) * fitz.Matrix(z, z)).irect
        ink[max(y - 1, 0) : v + 1, max(0, x - 1) : u + 1] = 0
    residual = []
    if ink.any():
        size = max(1, em // 3)
        joined = cv2.dilate(ink, np.ones((size, size), np.uint8))
        stats = cv2.connectedComponentsWithStats(joined)[2]
        for x, y, w, h, area in stats[1:]:
            if min(w, h) < em or max(w, h) < 4 * em:
                continue
            mass = int(ink[y : y + h, x : x + w].sum())
            if mass < em**2:
                continue
            residual.append(
                {
                    "box": rounded([x / z, y / z, (x + w) / z, (y + h) / z]),
                    "pixels": mass,
                }
            )
        if not residual:
            residual = _missing_lines(ink, em, z)
    if residual:
        reasons.add("unassigned_ink")
    from .coverage_detail import inspect_inside

    details = inspect_inside(pg, blocks, issues, owners, gray, z, detections)
    reasons.update(d["reason"] for d in details)
    pg["coverage"] = {
        "details": details,
        "regions": regions,
        "source_owners": owners,
        "unresolved": sorted(reasons),
        "residual": residual,
        "foreground_pixels": orig,
        "unclaimed_pixels": int(ink.sum()),
    }
    if reasons:
        issues.append(
            {
                "code": "source_coverage_review",
                "page": pg["number"],
                "reasons": sorted(reasons),
            }
        )

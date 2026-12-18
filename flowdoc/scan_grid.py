"""Detect physically ruled scan cells and merged neighbours from local line support."""

from itertools import pairwise
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .parse import inside, linestring, overlap, row_groups
from .table_grid import MAX_COLUMN_EDGES, grid_buckets


def _tracks(ink, em):
    """Return row centres and a tolerant strip mask for each visible rule."""

    def kernel(w, h=1):
        return np.ones((max(1, round(h)), max(1, round(w))), np.uint8)

    # A small perpendicular allowance tolerates scanner jitter. Close
    # sub-glyph voids but do not extend a mark through an entire cell.
    strip = cv2.dilate(ink, kernel(1, em / 9))
    strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, kernel(em / 4))
    strip = cv2.morphologyEx(strip, cv2.MORPH_OPEN, kernel(em * 1.7))
    proj = strip.sum(axis=1)
    # A header divider may span just one row of an arbitrarily long table.
    # Its length must be significant in type units, not in page units.
    indices = np.flatnonzero(proj >= 1.7 * em)
    if not len(indices):
        return [], []
    centers = []
    masks = []
    for band in np.split(indices, np.where(np.diff(indices) > em / 6)[0] + 1):
        if band[-1] - band[0] > em / 2:
            continue
        active = band[proj[band] >= proj[band].max() * 0.7]
        centers.append(float(np.median(active)))
        masks.append(np.max(strip[band], axis=0))
    return centers, masks


def _junctions(positions, masks, crossings, across, em):
    # A ruling must terminate at two grid tracks. Detached strokes from
    # neighbouring text may be collinear, but do not reach the junctions.
    axes = []
    clean = []
    for y, mask in zip(positions, masks):
        marked = np.flatnonzero(mask)
        if not marked.size:
            continue
        runs = np.split(marked, np.where(np.diff(marked) > 1)[0] + 1)
        keep = np.zeros_like(mask)
        connected = False
        for run in runs:
            edges = [
                v
                for v, perp in zip(crossings, across)
                if run[0] - em / 5 <= v <= run[-1] + em / 5
                and perp[max(0, round(y - em / 5)) : round(y + em / 5) + 1].any()
            ]
            if len(edges) >= 2:
                keep[run] = 1
                connected = True
            elif edges and len(run) > em * 2:
                # A long broken segment creates ambiguity. Never turn it
                # into a blank and merge cells across it.
                keep[run] = 1
        if connected:
            axes.append(y)
            clean.append(keep)
    return axes, clean


def _sides(axes, masks):
    # Ignore corners where a perpendicular stroke alone could impersonate
    # a boundary. Refuse partially erased or dotted edges.
    edges = []
    for mask in masks:
        row = []
        for a, b in pairwise(axes):
            pad = (b - a) / 8
            fraction = mask[round(a + pad) : round(b - pad)].mean()
            if fraction >= 0.72:
                row.append(True)
            elif fraction <= 0.22:
                row.append(False)
            else:
                return
        edges.append(row)
    return edges


def rectangles(horizontal, vertical):
    """Join only cells separated by a confidently absent rule.
    Reject L shapes and interior barriers, never guess the missing cell.
    """
    rows, cols = len(horizontal) - 1, len(vertical) - 1
    if (
        rows < 2
        or cols < 2
        or not all(horizontal[0] + horizontal[-1] + vertical[0] + vertical[-1])
    ):
        return
    if any(len(row) != cols for row in horizontal) or any(
        len(col) != rows for col in vertical
    ):
        return
    cells = []
    seen = set()
    for i in range(rows):
        for j in range(cols):
            if (i, j) in seen:
                continue
            todo = [(i, j)]
            members = set()
            while todo:
                r, c = todo.pop()
                if (r, c) in members:
                    continue
                members.add((r, c))
                if not vertical[c][r]:
                    todo.append((r, c - 1))
                if not vertical[c + 1][r]:
                    todo.append((r, c + 1))
                if not horizontal[r][c]:
                    todo.append((r - 1, c))
                if not horizontal[r + 1][c]:
                    todo.append((r + 1, c))
            end = max(r for r, c in members) + 1
            stop = max(c for r, c in members) + 1
            if (
                len(members) != (end - i) * (stop - j)
                or min(c for r, c in members) != j
            ):
                return
            if any(
                (c > j and vertical[c][r]) or (r > i and horizontal[r][c])
                for r, c in members
            ):
                return
            seen.update(members)
            cells.append((i, j, end, stop))
    return cells


def detect_grid(page, box, unit):
    region = fitz.Rect(box)
    if region.is_empty or unit <= 0:
        return
    scale = min(36 / unit, 2600 / max(region.width, region.height))
    if scale * unit < 10:
        return
    clip = (region + (-unit / 2, -unit / 2, unit / 2, unit / 2)) & page.rect
    pix = page.get_pixmap(
        clip=clip, matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False
    )
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    neutral = rgb.max(axis=2)
    # Local contrast catches faint rules without turning paper tint into ink.
    em = unit * scale
    gray = cv2.GaussianBlur(neutral, (0, 0), sigmaX=em / 8)
    delta = cv2.subtract(gray, neutral)
    floor = max(6, float(np.percentile(delta, 98)) / 8)
    ink = (delta > floor).astype(np.uint8)
    xs, v = _tracks(ink.T, em)
    ys, h = _tracks(ink, em)
    xs, v = _junctions(xs, v, ys, h, em)
    ys, h = _junctions(ys, h, xs, v, em)
    if not (3 <= len(xs) <= MAX_COLUMN_EDGES and 3 <= len(ys) <= 201):
        return
    if min(min(np.diff(xs)), min(np.diff(ys))) < em * 0.65:
        return
    horizontal = _sides(xs, h)
    vertical = _sides(ys, v)
    if not horizontal or not vertical:
        return
    cells = rectangles(horizontal, vertical)
    if not cells:
        return
    x = [round((i + pix.x) / scale, 3) for i in xs]
    y = [round((i + pix.y) / scale, 3) for i in ys]
    bounds = [x[0], y[0], x[-1], y[-1]]
    if min(overlap(bounds, box), overlap(box, bounds)) < 0.85:
        return
    return x, y, cells


def _cell_flow(rows, rect, em):
    """Fit editable paragraphs to measured baselines in a spacious cell."""
    if len(rows) < 2 or rect[3] - rect[1] < (len(rows) + 1) * em * 1.2:
        return
    if any(
        not s["text"].strip() or any(ch in s["text"] for ch in "\n\t\r")
        for row in rows
        for s in row
    ):
        return
    result = []
    previous = 0
    for row in rows:
        baseline = median(s["y"] for s in row) - rect[1]
        if baseline - previous < em * 0.82 or baseline > rect[3] - rect[1]:
            return
        if any(s.get("vertical") or s["box"][0] < rect[0] - em / 4 for s in row):
            return
        previous = baseline
        groups = []
        for s in row:
            if not groups or s["box"][0] - groups[-1][-1]["box"][2] > 1.5 * em:
                groups.append([])
            groups[-1].append(s)
        offsets = [round(max(0, g[0]["box"][0] - rect[0]), 2) for g in groups]
        text = "\t".join(linestring(g) for g in groups)
        if offsets[-1] + em > rect[2] - rect[0] or "".join(text.split()) != "".join(
            linestring(row).split()
        ):
            return
        result.append(dict(baseline=round(baseline, 2), offsets=offsets, text=text))
    return result


def table_from_grid(page, region, spans):
    items = [s for s in spans if inside(s, region)]
    if len(items) < 4 or any(
        any(s.get(k) for k in ("expr", "parts", "latex", "lead", "system", "vertical"))
        or s.get("source") != "ocr"
        for s in items
    ):
        return
    unit = median(s["size"] for s in items)
    grid = detect_grid(page, region, unit)
    if not grid:
        return
    xs, ys, coords = grid
    box = [xs[0], ys[0], xs[-1], ys[-1]]
    if any(inside(s, region) != inside(s, box) for s in spans):
        return
    rects = [[xs[j], ys[i], xs[k], ys[t]] for i, j, t, k in coords]
    buckets = grid_buckets(rects, xs, ys, items)
    if not buckets:
        return
    cells = []
    occupied_rows = set()
    occupied_cols = set()
    for rect, (i, j, t, k, g) in zip(rects, buckets):
        # A joined OCR row straddling a real divider cannot be assigned
        # safely. Retain the original path rather than split a number.
        if any(overlap(s["box"], rect) < 0.78 for s in g):
            return
        rows = row_groups(g)
        if g:
            occupied_rows.add(i)
            occupied_cols.add(j)
        cells.append(
            dict(
                r=i,
                c=j,
                rs=t - i,
                cs=k - j,
                box=rect,
                text="\n".join(linestring(group) for group in rows),
                ids=[s["id"] for s in g],
            )
        )
        if flow := _cell_flow(rows, rect, unit):
            cells[-1].update(
                scan_lines=flow, text="\n".join(line["text"] for line in flow)
            )
    if min(len(occupied_rows), len(occupied_cols)) < 2:
        return
    if len(occupied_cols) * 2 < len(xs) - 1:
        return
    return dict(
        kind="table",
        method="ruled_scan",
        box=box,
        ids=[s["id"] for s in items],
        cells=cells,
        widths=np.diff(xs).tolist(),
        heights=np.diff(ys).tolist(),
        size=unit,
    )


def ruled_tables(page, layout, spans, tabs, figures, issues, exclude=()):
    for d in layout:
        if d["type"] != "table" or d["score"] < 0.8:
            continue
        region = d["box"]
        if any(
            max(overlap(region, t["box"]), overlap(t["box"], region)) > 0.1
            for t in tabs
        ):
            continue
        if any(overlap(f, region) > 0.1 or overlap(region, f) > 0.1 for f in figures):
            continue
        if any(v["type"] == "seal" and overlap(v["box"], region) > 0.1 for v in layout):
            continue
        table = table_from_grid(
            page, region, [s for s in spans if s["id"] not in exclude]
        )
        if table and not any(set(table["ids"]).intersection(t["ids"]) for t in tabs):
            tabs.append(table)
            issues.append(
                dict(code="ruled_scan", page=page.number + 1, box=table["box"])
            )


def layered_tables(page, layout, spans, figures, tabs, issues):
    """Commit a graphic and its enclosing table together or neither."""
    from .scan_layers import propose_layer

    layers = []
    for d in layout:
        if d["type"] != "seal" or d["score"] < 0.85:
            continue
        r = d["box"]
        if any(
            max(overlap(r, o["box"]), overlap(o["box"], r)) > 0.05
            for o in layers + tabs
        ):
            continue
        candidates = [
            m for m in layout if m["type"] == "table" and overlap(r, m["box"]) > 0.05
        ]
        covered = [f for f in figures if overlap(r, f) > 0.05 or overlap(f, r) > 0.05]
        if covered and (
            not candidates
            or any(min(overlap(r, f), overlap(f, r)) < 0.9 for f in covered)
        ):
            continue
        if any(
            m["type"] in {"chart", "image", "display_formula", "inline_formula"}
            and m["score"] > 0.6
            and max(overlap(r, m["box"]), overlap(m["box"], r)) > 0.1
            for m in layout
        ):
            continue
        layer = propose_layer(page, r, spans)
        if not layer or any(
            set(layer["ids"]).intersection(other["ids"]) for other in layers + tabs
        ):
            continue
        if candidates:
            if len(candidates) != 1:
                continue
            area = candidates[0]["box"]
            if (
                candidates[0]["score"] < 0.8
                or overlap(r, area) < 0.95
                or any(
                    overlap(m["box"], area) > 0.05
                    for m in layout
                    if m is not d and m["type"] == "seal"
                )
                or any(overlap(f, area) > 0.05 for f in figures if f not in covered)
                or any(overlap(t["box"], area) > 0.05 for t in tabs)
            ):
                continue
            table = table_from_grid(
                page, area, [s for s in spans if s["id"] not in layer["ids"]]
            )
            if not table or any(
                set(table["ids"]).intersection(other["ids"]) for other in layers + tabs
            ):
                continue
            for f in covered:
                figures.remove(f)
            tabs.append(table)
            issues.append(
                dict(code="ruled_scan", page=page.number + 1, box=table["box"])
            )
        elif not any(inside(s, r) and s["id"] not in layer["ids"] for s in spans):
            continue
        layers.append(layer)
        issues.append(
            dict(
                code="source_stamp",
                page=page.number + 1,
                box=r,
                labels=len(layer["ids"]),
            )
        )
    if layers:
        _add_ink(page, layers, spans, layout, tabs, figures, issues)
    return layers


def _add_ink(page, layers, spans, layout, tabs, figures, issues):
    import hashlib
    from .scan_ink import propose_ink

    protected = (
        figures
        + [t["box"] for t in tabs]
        + [
            d["box"]
            for d in layout
            if d["type"]
            in {"display_formula", "inline_formula", "table", "image", "chart"}
        ]
    )
    for layer in list(layers):
        parent = layer["box"]
        if any(overlap(parent, r) for r in protected):
            continue
        candidate = propose_ink(page, parent, spans)
        if not candidate:
            continue
        box, raw, ids = candidate
        if any(overlap(box, r) for r in protected) or any(
            set(ids).intersection(other["ids"])
            or (other is not layer and overlap(box, other["box"]))
            for other in layers
        ):
            continue
        texts = {s["id"]: s["text"] for s in spans}
        layers.append(
            dict(
                kind="ink",
                ids=ids,
                box=box,
                parent_box=parent,
                alt=" ".join(texts[k] for k in ids),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
        issues.append(dict(code="ink_review", page=page.number + 1, box=box))

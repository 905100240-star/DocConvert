"""Fit non-overlapping table grids to RT-DETR cell detections and visible rules."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .cell_values import CELL_SCALE, value_checks
from .evidence import preserves_values
from .inference import raster
from .math_scan import infer_expr
from .parse import inside, linestring, overlap, rounded, row_groups
from .regions import grid_lines
from .table_grid import MAX_COLUMN_EDGES
from .table_repair import joint_labels, reconcile


def boundaries(values, eps):
    clusters = []
    for v in sorted(values):
        if not clusters or v - clusters[-1][0] > eps:
            clusters.append([])
        clusters[-1].append(v)
    return [round(median(vals), 2) for vals in clusters]


def topology(rects):
    if len(rects) < 4:
        return
    axes = []
    for i in (0, 1):
        eps = min(5, max(1.6, median(b[i + 2] - b[i] for b in rects) * 0.17))
        edges = boundaries([b[k] for b in rects for k in (i, i + 2)], eps)
        if (
            len(edges) < 3
            or len(edges) > (MAX_COLUMN_EDGES if i == 0 else 201)
            or min(np.diff(edges)) < 3
        ):
            return
        axes.append(edges)
    xs, ys = axes
    used = set()
    cells = []
    for x, y, u, v in rects:
        l, r = [min(range(len(xs)), key=lambda i: abs(xs[i] - a)) for a in (x, u)]
        t, b = [min(range(len(ys)), key=lambda j: abs(ys[j] - a)) for a in (y, v)]
        indices = {(i, j) for i in range(t, b) for j in range(l, r)}
        if not indices or used & indices:
            return
        used.update(indices)
        cells.append((t, l, b, r))
    # Never fill unobserved rows/columns just to force a rectangular table.
    if len(used) != (len(xs) - 1) * (len(ys) - 1):
        return
    return xs, ys, sorted(cells)


def crop_ink(page, box):
    im = raster(page, box, CELL_SCALE)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    m = np.uint8(gray < 155)
    count, lab, stats, centers = cv2.connectedComponentsWithStats(m)
    keep = []
    for j in range(1, count):
        x, y, a, b, area = stats[j]
        if (
            area < 4
            or (a > w * 0.65 and (y < h * 0.16 or y + b > h * 0.84))
            or (b > h * 0.65 and (x < w * 0.08 or x + a > w * 0.92))
        ):
            continue
        if y + b <= h * 0.1 or y >= h * 0.9 or x + a < w * 0.035 or x > w * 0.965:
            continue
        keep.append(j)
    if not keep:
        return None, False, False, False
    ys, xs = np.where(np.isin(lab, keep))
    im = im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    hh, ww = im.shape[:2]
    # A short, isolated midline is a meaningful placeholder even if only one
    # pixel thick. Exclude full-width lines, borders and attached characters.
    if (
        len(keep) == 1
        and 0.09 * h < ww < 0.42 * h
        and ww < 0.38 * w
        and ww >= 4 * hh
        and 0.35 * h < centers[keep[0], 1] < 0.65 * h
        and stats[keep[0], 4] > 0.7 * hh * ww
    ):
        return im, False, False, True
    if hh < 3 or ww < 3:
        return None, False, False, False
    dots = (
        3 <= len(keep) <= 12
        and hh < 0.28 * h
        and max(stats[i, 2] for i in keep) < 0.17 * w
    )
    bars = any(
        stats[i, 2] > ww * 0.55
        and stats[i, 3] < hh * 0.14
        and 0.26 < (centers[i, 1] - ys.min()) / hh < 0.72
        for i in keep
    )
    return im, dots, bars, False


def reread_cell(page, models, box, items):
    """Supplement blank cells only on ink evidence. Preserve the original observations."""
    if any(s["source"] != "ocr" for s in items):
        return None
    before = "".join(s["text"] for s in items)
    if len(before) > 15:
        return None
    im, dots, bars, dash = crop_ink(page, box)
    if im is None:
        return None
    h, w = im.shape[:2]
    if dash:
        return dict(text="-", confidence=0.95, method="dash") if not items else None
    if dots and not re.search(r"\w", before):
        # Points may be rules, ellipses or scanned noise; never invent punctuation.
        return None
    if bars and 0.18 < w / h < 1.5 and (not before or before.isdecimal()):
        m = infer_expr(models, im, before)
        if m and re.fullmatch(r"\[\d{1,4}/\d{1,4}\]", m["expr"]) and m["votes"] >= 2:
            digits = re.sub(r"\D", "", m["expr"])
            if not before or before == digits:
                return dict(text=digits, method="mfr", **m)
    # Numeric direction errors require table context and a second recognizer.
    if len(items) > 1 or before.isdigit():
        return None
    pad = max(3, round(h * 0.14))
    im = cv2.copyMakeBorder(
        im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    text, score = models.recognize(im)
    if score < 0.93 or not text.strip() or text == before or "#" in text:
        return None
    if not items:
        if score > 0.979 and re.fullmatch(r"[\d.]+|[一-鿿]{2,8}", text):
            return dict(text=text, confidence=score, method="rec6")
        return None
    if (
        re.fullmatch("[一-鿿]{3,}", before)
        and len(text) == len(before) + 1
        and text.endswith(before)
        and score > 0.975
    ):
        return dict(text=text, confidence=score, method="rec6")
    if (
        len(text) >= len(before)
        and preserves_values(before, text)
        and score > items[0]["confidence"] + 0.01
        and len(text) <= len(before) + 2
    ):
        return dict(text=text, confidence=score, method="rec6")
    return None


def propose_table(page, region, models, spans=(), trace=None):
    r = fitz.Rect(region)
    xs, ys = grid_lines(page, r)
    kind = "wired" if len(xs) >= 2 or len(ys) >= 2 else "wireless"
    clip = (r + (-3, -3, 3, 3)) & page.rect
    img = raster(page, clip)
    detections = models.cells(img, kind)
    boxes = []
    for _, score, x, y, u, v in detections:
        if score < 0.6:
            continue
        b = [
            float(x) / 4 + clip.x0,
            float(y) / 4 + clip.y0,
            float(u) / 4 + clip.x0,
            float(v) / 4 + clip.y0,
        ]
        if b[2] - b[0] < 3 or b[3] - b[1] < 3:
            continue
        if any(min(overlap(b, z), overlap(z, b)) > 0.8 for z in boxes):
            continue
        boxes.append(b)
    grid = topology(boxes)
    candidates = [s for s in spans if inside(s, region)]
    if not grid and trace is not None:
        grid = reconcile(
            boxes, candidates, (xs, ys), trace, lambda rect: grid_lines(page, rect)
        )
    if grid:
        a, b, _ = grid
        if overlap(r, [a[0], b[0], a[-1], b[-1]]) < 0.7:
            grid = None
        # Strong full-length rules are a veto for a model that collapses rows.
        if len(xs) > len(a) + 1 or len(ys) > len(b) + 1:
            grid = None
        if grid and trace is not None and candidates:
            cells = joint_labels(a, b, grid[2], candidates, xs)
            if len(cells) < len(grid[2]):
                trace["repeated_group_labels"] = len(grid[2]) - len(cells)
                grid = a, b, cells
    return kind, boxes, grid


def model_tables(
    page, layout, spans, tabs, figs, models, issues, *, exclude=(), ocr=None
):
    for index, d in enumerate(layout):
        r = d["box"]
        if d["type"] != "table" or d["score"] < 0.60:
            continue
        if any(
            overlap(r, t["box"]) > 0.20 or overlap(t["box"], r) > 0.20 for t in tabs
        ):
            continue
        if any(overlap(r, f) > 0.20 for f in figs):
            continue
        if (r[2] - r[0]) < 24 or (r[3] - r[1]) < 12:
            continue
        trace = {}
        kind, boxes, grid = propose_table(page, r, models, spans, trace)
        d["cells_model"] = kind
        d["cell_candidates"] = [rounded(b) for b in boxes]
        if not grid:
            continue
        xs, ys, topo = grid
        region = [xs[0], ys[0], xs[-1], ys[-1]]
        # Rereads replace entries in the live evidence list. Preserve that
        # identity even when another region on the page owns stamp labels.
        items = [s for s in spans if inside(s, region)]
        if any(s["id"] in exclude for s in items):
            continue
        if trace and any(inside(s, r) != inside(s, region) for s in spans):
            continue
        if not items or any(s["id"] in t["ids"] for s in items for t in tabs):
            continue
        if any(s.get("latex") for s in items):
            continue
        if len(items) < 0.18 * len(topo):
            continue
        buckets = []
        for i, j, end, stop in topo:
            box = [xs[j], ys[i], xs[stop], ys[end]]
            g = [s for s in items if inside(s, box)]
            buckets.append((box, g))
        owners = [s["id"] for _, bucket in buckets for s in bucket]
        if len(owners) != len(items) or len(set(owners)) != len(items):
            issues.append(dict(code="cell_ownership", box=region, page=page.number + 1))
            continue
        if any(overlap(s["box"], box) < 0.55 for box, g in buckets for s in g):
            continue
        if trace:
            d["cell_repair"] = trace
        cells = []
        em = median(s["size"] for s in items)
        enabled = len(topo) <= 120
        checked = value_checks(
            page, models, ocr, topo, buckets, issues, crop_ink=crop_ink, enabled=enabled
        )
        for n, ((i, j, end, stop), (box, g)) in enumerate(zip(topo, buckets)):
            extra = checked.get(n)
            # A fraction with exactly the original digits can still recover
            # its stacked layout. This path cannot replace those digits.
            if (
                not extra
                and enabled
                and (n not in checked or (len(g) == 1 and g[0]["text"].isdecimal()))
            ):
                extra = reread_cell(page, models, box, g)
            if extra:
                anchor = g[0] if checked.get(n) else {}
                new = dict(
                    id=f"{page.number + 1}:cell{index}.{i}.{j}",
                    box=anchor.get("box", box),
                    source="ocr",
                    initial=g,
                    y=anchor.get("y", box[-1] - 1),
                    size=anchor.get("size", em),
                    vertical=False,
                    **extra,
                )
                for old in g:
                    spans.remove(old)
                spans.append(new)
                g = [new]
            cells.append(
                dict(
                    r=i,
                    c=j,
                    rs=end - i,
                    cs=stop - j,
                    ids=[s["id"] for s in g],
                    box=box,
                    text="\n".join(linestring(row) for row in row_groups(g)),
                    expr=g[0].get("expr") if len(g) == 1 else None,
                )
            )
        ids = [sid for c in cells for sid in c["ids"]]
        tabs.append(
            dict(
                kind="table",
                model=kind,
                box=region,
                ids=ids,
                cells=cells,
                widths=np.diff(xs).tolist(),
                heights=np.diff(ys).tolist(),
                size=em,
            )
        )
        issues.append(
            dict(code="cell_grid_review", model=kind, box=r, page=page.number + 1)
        )

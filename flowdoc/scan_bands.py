"""Recover a common gutter between prose and stacked, captioned drawings."""

from itertools import groupby, pairwise

import numpy as np
import pymupdf as fitz

from .parse import overlap, union
from .plan import para
from .table_grid import MAX_COLUMN_EDGES


def _trim_overlap(pic, caption, page):
    """A separate caption must not also appear as pixels in the drawing."""
    x, y, u, v = caption["box"]
    l, t, r, d = pic["box"]
    if d <= y:
        return pic
    if page is None or pic.get("clip_parts") or pic.get("source_code"):
        return
    h = v - y
    # Seek a paper strip across the entire picture, within the overlapping
    # edge only. Reject non-caption ink below it or a connected drawing.
    scale = min(4, 2048 / (r - l))
    px = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        clip=fitz.Rect(l, y, r, d),
        colorspace=fitz.csGRAY,
    )
    if min(px.width, px.height) < 3:
        return
    img = np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width)
    paper = img.min(axis=1) > 220
    cuts = np.flatnonzero(paper[:-1] & paper[1:])
    if not len(cuts):
        return
    i = int(cuts[0]) + 1
    xs = np.nonzero(img[i:] < 210)[1]
    if len(xs) and (
        (px.x + xs.min()) / scale < x - h / 4 or (px.x + xs.max()) / scale > u + h / 4
    ):
        return
    cut = (px.y + i) / scale
    return dict(pic, box=[l, t, r, cut], caption_edge=d)


def _columns(pics):
    """Cluster overlapping x intervals. Rectangles in one stack must be disjoint."""
    columns = []
    for pic in sorted(pics, key=lambda v: v["box"][0]):
        if pic.get("choice") or pic.get("width") or pic.get("method"):
            return
        x, _, r, _ = pic["box"]
        if r <= x:
            return
        if not columns or union(columns[-1])[2] <= x:
            columns.append([])
        elif any(min(other["box"][2], r) - x < (r - x) / 2 for other in columns[-1]):
            return
        columns[-1].append(pic)
    for stack in columns:
        stack.sort(key=lambda v: v["box"][1])
        if any(a["box"][3] > b["box"][1] for a, b in pairwise(stack)):
            return
    return columns


def _panel(group, sources, titles, em, page):
    pics = [b for b in group if b["kind"] == "figure"]
    if len(pics) < 2 or any(b["kind"] not in ("p", "figure") for b in group):
        return
    stacks = _columns(pics)
    if (
        not stacks
        or len(stacks) + 1 >= MAX_COLUMN_EDGES
        or not any(len(c) > 1 for c in stacks)
    ):
        return
    prose = []
    attached = {}
    for b in group:
        if b["kind"] != "p":
            continue
        if b.get("method") or b.get("lines") != 1 or not b.get("ids") or b.get("rule"):
            return
        originals = [sources[sid] for sid in b["ids"]]
        body = []
        for s in originals:
            x, y, u, v = s["box"]
            # Only independently detected captions may be detached from a line.
            if not any(overlap(s["box"], r) > 0.75 for r in titles):
                body.append(s)
                continue
            if s.get("expr") or s.get("vertical") or s.get("parts"):
                return
            choices = []
            for pic in pics:
                l, t, r, d = pic["box"]
                # A padded detector box may overlap the caption's ascenders.
                # The caption centre still has to lie outside the drawing.
                if (
                    l <= x < u <= r
                    and (v + y) / 2 > d
                    and y - d < em
                    and abs(u + x - l - r) < (r - l) / 2
                ):
                    choices.append(pic)
            if len(choices) != 1 or id(choices[0]) in attached:
                return
            caption = para([[s]], u - x, x, em)
            attached[id(choices[0])] = caption
        if body:
            if len(body) == len(originals):
                prose.append(b)
            else:
                x, _, u, _ = union(body)
                prose.append(para([body], u - x, x, em))
        if len(body) != len(originals) and "".join(
            "".join(s["text"] for s in originals).split()
        ) != "".join("".join(r["text"] for r in b["runs"]).split()):
            return
    if len(prose) < 2 or not attached:
        return
    if any(a["box"][3] > b["box"][1] + em / 4 for a, b in pairwise(prose)):
        return
    l, t, r, b = union(prose)
    x, y, u, v = union(pics)
    if min(b, v) - max(t, y) < max(b - t, v - y) / 2 or r - l < 3 * em:
        return
    cells = []
    for stack in stacks:
        cell = []
        for pic in stack:
            if cell and cell[-1]["box"][3] > pic["box"][1]:
                return
            cell.append(pic)
            if id(pic) in attached:
                trimmed = _trim_overlap(pic, attached[id(pic)], page)
                if not trimmed:
                    return
                cell[-1] = trimmed
                cell.append(attached[id(pic)])
        cells.append(cell)
    if x - r > em / 4:
        cells.insert(0, prose)
    elif l - u > em / 4:
        cells.append(prose)
    else:
        return
    widths = [union(cell)[2] - union(cell)[0] for cell in cells]
    return {
        "kind": "panel",
        "method": "stacked_drawings",
        "box": union(group),
        "widths": widths,
        "rows": [cells],
    }


def _staggered(blocks, em):
    """An overlapping row of illustrations can have very different top edges."""
    for ispic, items in groupby(blocks, key=lambda v: v["kind"] == "figure"):
        seq = list(items)
        if (
            not ispic
            or len(seq) < 2
            or len(seq) >= MAX_COLUMN_EDGES
            or any(b.get("choice") or b.get("method") or b.get("width") for b in seq)
        ):
            yield from seq
            continue
        tops = [b["box"][1] for b in seq]
        # Require a single connected vertical band, not two unrelated pairs.
        ordered = sorted(seq, key=lambda p: p["box"][1])
        if max(tops) - min(tops) < em or not all(
            any(
                min(a["box"][3], b["box"][3]) - b["box"][1]
                > min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]) / 3
                for a in ordered[:i]
            )
            for i, b in enumerate(ordered)
            if i
        ):
            yield from seq
            continue
        seq_x = sorted(seq, key=lambda v: v["box"][0])
        # Detection edges can touch within one small fraction of a glyph.
        if any(
            a["box"][2] - b["box"][0] > min(em / 10, (a["box"][2] - a["box"][0]) / 50)
            for a, b in pairwise(seq_x)
        ):
            yield from seq
            continue
        yield {
            "kind": "panel",
            "method": "staggered_drawings",
            "box": union(seq),
            "widths": [v["box"][2] - v["box"][0] for v in seq_x],
            "rows": [[[v] for v in seq_x]],
        }


def arrange(blocks, lookup, layout, em, page=None):
    """Only work within one existing column and one connected vertical band."""
    if em <= 0 or not all(v.get("box") for v in blocks):
        return blocks
    titles = [
        r["box"] for r in layout if r["type"] == "figure_title" and r["score"] >= 0.6
    ]
    groups = []
    edge = None
    for b in blocks:
        if edge is None or b["box"][1] >= edge - em / 10:
            groups.append([])
            edge = b["box"][3]
        groups[-1].append(b)
        edge = max(edge, b["box"][3])
    result = []
    for g in groups:
        panel = _panel(g, lookup, titles, em, page) if titles else None
        if panel:
            result.append(panel)
        else:
            result.extend(_staggered(g, em))
    return result

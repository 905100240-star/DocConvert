"""Combine layout proposals with PDF evidence. Native content wins conflicts."""

import re
from collections import Counter
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .parse import inside, linestring, overlap, rounded, row_groups, union
from .table_grid import MAX_COLUMN_EDGES


def graphics(page, layout, spans, images, issues):
    boxes = []
    candidates = [
        (d["box"], d["score"])
        for d in layout
        if d["type"] in ("image", "chart", "seal", "header_image", "footer_image")
        and d["score"] >= 0.58
    ]
    for rect, score in candidates + [(b, 1.0) for b in images]:
        r = fitz.Rect(rect)
        if min(r.width, r.height) < 3 or any(overlap(r, b) > 0.76 for b in boxes):
            continue
        # Snap to a real embedded image where it has nearly the same extent.
        for b in images:
            if min(overlap(r, b), overlap(b, r)) > 0.75:
                r |= fitz.Rect(b)
        if any(overlap(b, r) > 0.72 for b in boxes):
            continue
        embedded = [s for s in spans if inside(s, r)]
        prose = any(
            len(s["text"]) > 32 or len(re.findall("[\u3400-\u9fff]", s["text"])) > 10
            for s in embedded
        )
        covered = any(
            d["type"] in ("text", "table", "abstract", "doc_title", "display_formula")
            and d["score"] > 0.75
            and overlap(d["box"], r) > 0.65
            for d in layout
        )
        if prose or covered or overlap(page.rect, r) > 0.5:
            issues.append(
                dict(code="graphic_conflict", box=rounded(r), page=page.number + 1)
            )
            continue
        boxes.append(rounded(r))
    # PDFs may use overlapping image masks. Join their painted extent so a
    # transparent margin never repeats a strip of the adjacent photo.
    merged = []
    for rect in boxes:
        r = fitz.Rect(rect)
        for a in merged[:]:
            if not r.intersects(fitz.Rect(a)):
                continue
            joined = r | fitz.Rect(a)
            if overlap(page.rect, joined) > 0.48 or any(
                inside(s, joined) and len(s["text"]) > 32 for s in spans
            ):
                continue
            if min(overlap(r, a), overlap(a, r)) < 0.015:
                continue
            r = joined
            merged.remove(a)
        merged.append(rounded(r))
    boxes = merged
    # Small aligned photos often form a single figure with distance or axis labels in the gaps.
    # Keep grids together only when surrounding whitespace contains no prose.
    for axis in (0, 1):
        if (
            axis
            and any(d["type"] == "table" for d in layout)
            and any(s["source"] == "ocr" for s in spans)
        ):
            # Stacked option diagrams beside a table each belong to their own row.
            continue
        done = []
        for b in sorted(boxes, key=lambda b: (b[axis], b[1 - axis])):
            for j, a in enumerate(done):
                k = 1 - axis
                if abs(b[k] - a[k]) > 7 or abs(b[k + 2] - a[k + 2]) > 7:
                    continue
                if (
                    not -1
                    <= b[axis] - a[axis + 2]
                    <= min(24, 0.27 * (b[axis + 2] - b[axis]))
                ):
                    continue
                r = fitz.Rect(a) | fitz.Rect(b)
                if overlap(page.rect, r) > 0.46:
                    continue
                if any(
                    inside(s, r)
                    and not (inside(s, b) or inside(s, a))
                    and (len(s["text"]) > 6 or re.search("[\u3400-\u9fff]", s["text"]))
                    for s in spans
                ):
                    continue
                done[j] = rounded(r)
                break
            else:
                done.append(b)
        boxes = done
    return boxes


def grid_lines(page, rect):
    zoom = 4.0
    pix = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom),
        clip=fitz.Rect(rect) + (-3, -3, 3, 3),
        colorspace=fitz.csGRAY,
        alpha=False,
    )
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    def lines(im, origin):
        kernel = np.ones((1, max(8, im.shape[1] // 7)), np.uint8)
        marks = cv2.morphologyEx(im, cv2.MORPH_OPEN, kernel)
        idx = np.flatnonzero((marks > 0).mean(1) > 0.48)
        return [
            round((float(g.mean()) + origin) / zoom, 2)
            for g in np.split(idx, np.where(np.diff(idx) > 4)[0] + 1)
            if len(g)
        ]

    return lines(ink.T, pix.x), lines(ink, pix.y)


def more_tables(page, layout, spans, tabs, figs, issues):
    """Recover simple scanned grids, or unruled tables with repeated column centers."""
    for b in layout:
        if b["type"] != "table" or b["score"] < 0.72:
            continue
        r = b["box"]
        if any(overlap(r, t["box"]) > 0.24 for t in tabs) or any(
            overlap(r, f) > 0.25 for f in figs
        ):
            continue
        items = [s for s in spans if inside(s, r)]
        if not items or any(inside(s, t["box"]) for s in items for t in tabs):
            continue
        xs, ys = grid_lines(page, r)
        groups = row_groups(items)

        def fallback():
            issues.append(dict(code="table_as_text", box=r, page=page.number + 1))

        if len(xs) < 3:
            if (
                len(groups) < 3
                or len({len(g) for g in groups}) > 1
                or len(groups[0]) < 2
            ):
                fallback()
                continue
            gaps = [
                (
                    max(row[i]["box"][2] for row in groups),
                    min(row[i + 1]["box"][0] for row in groups),
                )
                for i in range(len(groups[0]) - 1)
            ]
            if min(right - left for left, right in gaps) < 1:
                fallback()
                continue
            xs = [r[0]] + [(a + b) / 2 for a, b in gaps] + [r[2]]
        if len(ys) < 3 and len(groups) >= 2:
            centers = [
                median((s["box"][1] + s["box"][3]) / 2 for s in g) for g in groups
            ]
            ys = [r[1]] + [(a + b) / 2 for a, b in zip(centers, centers[1:])] + [r[3]]
        if (
            not 3 <= len(xs) <= MAX_COLUMN_EDGES
            or not 3 <= len(ys) <= 201
            or min(np.diff(xs)) < 3
            or min(np.diff(ys)) < 3
        ):
            fallback()
            continue
        xs[0] = min(xs[0], r[0])
        xs[-1] = max(xs[-1], r[2])
        ys[0] = min(ys[0], r[1])
        ys[-1] = max(ys[-1], r[3])
        cells = []
        for i, (y, v) in enumerate(zip(ys, ys[1:])):
            for j, (x, u) in enumerate(zip(xs, xs[1:])):
                g = [s for s in items if inside(s, (x, y, u, v))]
                cells.append(
                    dict(
                        r=i,
                        c=j,
                        rs=1,
                        cs=1,
                        text="\n".join(linestring(t) for t in row_groups(g)),
                        ids=[s["id"] for s in g],
                    )
                )
        if sum(bool(c["ids"]) for c in cells) < 0.35 * len(cells):
            fallback()
            continue
        tabs.append(
            dict(
                kind="table",
                box=r,
                ids=[s["id"] for s in items],
                cells=cells,
                widths=np.diff(xs).tolist(),
                heights=np.diff(ys).tolist(),
                size=median(s["size"] for s in items),
            )
        )
        issues.append(dict(code="inferred_grid", page=page.number + 1, box=r))


def scripts(items):
    """Serialize baseline-relative scripts without changing source symbols."""
    size = max(s["size"] for s in items)
    base = median(s["y"] for s in items if s["size"] > size * 0.85)
    out = []
    for s in sorted(items, key=lambda s: s["box"][0]):
        text = s["text"].strip()
        if s["size"] < size * 0.86 and out and abs(s["y"] - base) > size * 0.12:
            slot = 1 if s["y"] > base else 2
            out[-1][slot] += text
        else:
            out.append([text, "", ""])
    return "".join(
        t + ("_{" + sub + "}" if sub else "") + ("^{" + sup + "}" if sup else "")
        for t, sub, sup in out
    )


def math_text(items, lines):
    """Only accept simple fractions supported by a real horizontal rule."""
    parts = []
    for line in lines:
        if line.height > 0.9 or line.width < 4:
            continue
        g = [s for s in items if line.x0 <= (s["box"][0] + s["box"][2]) / 2 <= line.x1]
        num = [s for s in g if s["y"] < line.y0 + 1]
        den = [s for s in g if s not in num]
        if not num or not den:
            continue
        items = [s for s in items if s not in g]
        parts.append((line.x0, "[" + scripts(num) + "/" + scripts(den) + "]"))
    tail = []
    for x, token in sorted(parts):
        left = [s for s in items if s["box"][0] < x]
        items = [s for s in items if s not in left]
        if left:
            tail.append(scripts(left))
        tail.append(token)
    if items:
        tail.append(scripts(items))
    return "".join(tail)


def serializable_native(items, expr):
    """Reject markup collisions before claiming any native source pieces."""
    from .quality import compact, math_symbols

    raw = compact("".join(s["text"].replace("\u00ad", "-") for s in items))
    return Counter(raw) == Counter(math_symbols(expr))


def formulas(page, layout, spans, claimed, objects, issues):
    for d in layout:
        if d["type"] != "display_formula" or d["score"] < 0.63:
            continue
        box = d["box"]
        items = [s for s in spans if s["id"] not in claimed and inside(s, box)]
        if not items:
            continue
        if all(s.get("expr") for s in items):
            continue
        if any(
            s["source"] == "ocr"
            or "\ufffd" in s["text"]
            or re.search("[\u3400-\u9fff]", s["text"])
            for s in items
        ):
            issues.append(dict(page=page.number + 1, code="formula_as_text", box=box))
            continue
        lines = [
            p["rect"]
            for p in page.get_drawings()
            if fitz.Rect(box).contains(p["rect"].tl)
        ]
        expr = math_text(items, lines)
        if not expr:
            continue
        # A number at the same baseline to the right belongs to this equation.
        y = (box[1] + box[3]) / 2
        labels = [
            s
            for s in spans
            if s["id"] not in claimed
            and s not in items
            and box[2] - 7 <= s["box"][0] < box[2] + 115
            and (
                abs((s["box"][1] + s["box"][3]) / 2 - y) < 6
                or (
                    box[3] - 2 <= s["box"][1] < box[3] + 3 and s["box"][0] < box[2] + 12
                )
            )
            and re.fullmatch(r"\(\d+[a-z]?\)", s["text"].strip())
        ]
        if len(labels) == 1:
            expr += "    " + labels[0]["text"].strip()
            items.extend(labels)
        if not serializable_native(items, expr):
            # Let the regular text planner retain the source pieces and baselines.
            issues.append(
                dict(
                    page=page.number + 1,
                    code="formula_as_text",
                    box=box,
                    reason="notation_conflict",
                    ids=[s["id"] for s in items],
                )
            )
            continue
        ids = [s["id"] for s in items]
        claimed.update(ids)
        objects.append(
            dict(kind="math", box=union(items), ids=ids, expr=expr, auto=True)
        )
        issues.append(dict(page=page.number + 1, code="formula_review", box=box))

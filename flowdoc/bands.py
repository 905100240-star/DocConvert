"""Derive continuous section boundaries from aligned text and graphic regions."""

from .parse import overlap


def layout_bands(layout, objects, w, h, left, right, gap):
    # A gutter can start and stop halfway down a page. Work with paragraph
    # boxes here: individual PDF words would introduce too many false gaps.
    # Page short edge supplies a stable
    # scale for model rectangles without token-level font evidence.
    unit = min(w, h)
    boxes = [o["box"] for o in objects if o["kind"] != "math"]
    for d in layout:
        b = d["box"]
        if d["score"] < 0.66 or d["type"] not in (
            "text",
            "abstract",
            "paragraph_title",
            "doc_title",
            "reference",
            "reference_content",
            "figure_title",
            "algorithm",
            "table",
            "content",
            "footnote",
            "display_formula",
        ):
            continue
        if b[2] - b[0] < unit * 0.05 or any(overlap(b, a) > 0.72 for a in boxes):
            continue
        boxes.append(b)
    if len(boxes) < 3:
        return None
    # Adjacent columns have a common y interval. Intersecting the projections
    # gives horizontal bands, then contiguous x spans within each band.
    rows = []
    for b in sorted(boxes, key=lambda x: x[1]):
        if not rows or b[1] >= rows[-1][1] - unit / 300:
            rows.append([b[1], b[3], [b]])
        else:
            rows[-1][1] = max(b[3], rows[-1][1])
            rows[-1][2].append(b)
    regions = []
    for a, b, group in rows:
        cols = []
        for x, _, u, _ in sorted(group):
            if not cols or x > cols[-1][1] + unit / 3000:
                cols.append([x, u])
            else:
                cols[-1][1] = max(cols[-1][1], u)
        cuts = [(c[1] + e[0]) / 2 for c, e in zip(cols, cols[1:])]
        if cuts and (
            min(right - left for left, right in cols) < unit * 0.06
            or b - a < unit * 0.04
        ):
            cuts = []
        regions.append([a, b, cuts, group])
    if not any(r[2] for r in regions):
        return None

    def compatible(row, cuts):
        return all(
            not any(g[0] + unit / 300 < x < g[2] - unit / 300 for x in cuts)
            for g in row[3]
        )

    for i, row in enumerate(regions):
        if row[2]:
            continue
        for k in (i - 1, i + 1):
            if not 0 <= k < len(regions):
                continue
            other = regions[k]
            if (
                other[2]
                and max(row[0] - other[1], other[0] - row[1]) < unit * 0.04
                and compatible(row, other[2])
            ):
                row[2] = other[2]
                break
    merged = []
    for r in regions:
        if (
            merged
            and len(merged[-1][2]) == len(r[2])
            and all(abs(a - b) < unit * 0.045 for a, b in zip(merged[-1][2], r[2]))
        ):
            cur = merged[-1]
            if r[1] - r[0] > cur[1] - cur[0] and compatible(cur, r[2]):
                cur[2] = r[2]
            cur[1] = r[1]
            cur[3].extend(r[3])
        else:
            merged.append(r)
    if len(merged) > 6:
        return None
    result = []
    for i, (y, end, cuts, group) in enumerate(merged):
        stop = (end + merged[i + 1][0]) / 2 if i + 1 < len(merged) else h
        edges = [left - gap / 2] + cuts + [w - right + gap / 2]
        widths = [round(v - u - gap, 2) for u, v in zip(edges, edges[1:])]
        if min(widths) < unit * 0.06:
            return None
        result.append([stop, cuts + [w], widths])
    return result

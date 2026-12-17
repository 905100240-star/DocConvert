"""Reconcile native rule intersections without erasing reliable cell spans."""

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from statistics import median

# A Word table supports at most 63 columns, delimited by 64 edges.
MAX_COLUMN_EDGES = 64


def grid_buckets(cells, xs, ys, content):
    """Map each token centre to one cell, with the same half-open rule as inside()."""
    columns = {x: i for i, x in enumerate(xs)}
    rows = {y: i for i, y in enumerate(ys)}
    owners = {}
    buckets = []
    for x, y, u, v in cells:
        c, e = columns[x], columns[u]
        r, f = rows[y], rows[v]
        items = []
        buckets.append((r, c, f, e, items))
        for a in range(r, f):
            for b in range(c, e):
                if (a, b) in owners:
                    return []
                owners[a, b] = items
    if len(owners) != (len(xs) - 1) * (len(ys) - 1):
        return []
    for s in content:
        x, y, u, v = s["box"]
        pos = (bisect_right(ys, (y + v) / 2) - 1, bisect_right(xs, (x + u) / 2) - 1)
        if pos not in owners:
            return []
        owners[pos].append(s)
    return buckets


def disjoint_grid(cells, xs, ys):
    """Prefer a complete inner partition over an overlapping outer envelope.

    A legitimate merged cell has no competing owners. Crossing proposals and
    holes are ambiguous. Do not invent boundaries there.
    """
    index_x, index_y = ({v: i for i, v in enumerate(axis)} for axis in (xs, ys))
    owners = {}
    rects = set()
    for raw in cells:
        a, b, c, d = [round(q, 1) for q in raw]
        r = (index_x[a], index_y[b], index_x[c], index_y[d])
        if r[0] >= r[2] or r[1] >= r[3]:
            return
        rects.add(r)
    for rect in sorted(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1])):
        a, b, c, d = rect
        for i in range(a, c):
            for j in range(b, d):
                inner = owners.setdefault((i, j), rect)
                if not (
                    a <= inner[0] and b <= inner[1] and c >= inner[2] and d >= inner[3]
                ):
                    return
    if len(owners) != (len(xs) - 1) * (len(ys) - 1):
        return
    by_owner = defaultdict(list)
    for loc, rect in owners.items():
        by_owner[rect].append(loc)
    result = []
    for rect, slots in by_owner.items():
        ii, jj = zip(*slots)
        a, b, c, d = min(ii), min(jj), max(ii) + 1, max(jj) + 1
        if (c - a) * (d - b) == len(slots):
            result.append([xs[a], ys[b], xs[c], ys[d]])
        else:
            # Only the remainder of the defective envelope is ambiguous.
            # Keep connected horizontal runs; never flatten unrelated rows.
            for j in sorted(set(jj)):
                row = sorted(i for i, y in slots if y == j)
                for _, cluster in groupby(enumerate(row), key=lambda v: v[1] - v[0]):
                    run = [i for _, i in cluster]
                    result.append([xs[run[0]], ys[j], xs[run[-1] + 1], ys[j + 1]])
    return sorted(result, key=lambda r: (r[1], r[0]))


def split_band(boxes, lines, em):
    """Only repeated baselines in distinct, unmerged columns support new rows."""
    if len(lines) < 3 or len(boxes) < 2 or em <= 0:
        return []
    observations = []
    for line in lines:
        hits = set()
        for span in line:
            x, _, u, _ = span["box"]
            if span.get("vertical"):
                continue
            for i, (left, _, right, _) in enumerate(boxes):
                if (
                    left <= (x + u) / 2 < right
                    and min(right, u) - max(left, x) >= (u - x) * 0.8
                ):
                    hits.add(i)
                    break
        observations.append(hits)
    support = Counter(i for row in observations for i in row)
    reliable = {i for i, n in support.items() if n >= len(lines) * 0.7}
    if len(reliable) < 2 or any(len(hits & reliable) < 2 for hits in observations):
        return []
    centers = [median((s["box"][1] + s["box"][3]) / 2 for s in row) for row in lines]
    pitch = [b - a for a, b in zip(centers, centers[1:])]
    if min(pitch) < max(em * 0.72, median(pitch) * 0.56):
        return []
    return [round((a + b) / 2, 2) for a, b in zip(centers, centers[1:])]


def internal_columns(lines, left, right, em):
    """Find persistent aligned subcolumns inside a broad ruled column.

    Ignore ragged labels and words separated by ordinary spaces. Only columns
    with multiple independently recurring, narrow groups are subdivided.
    """
    groups = []
    for row in lines:
        parts = []
        for s in row:
            x, _, u, _ = s["box"]
            if not left <= (x + u) / 2 < right:
                continue
            if parts and x - parts[-1][1] < em * 0.65:
                parts[-1][1] = max(u, parts[-1][1])
            else:
                parts.append([x, u])
        groups.append(parts)
    if len(groups) < 3 or len(groups[0]) < 2 or len({len(g) for g in groups}) != 1:
        return []
    columns = list(zip(*groups))
    for col in columns:
        if any(u - x > em * 6 for x, u in col):
            return []
        anchors = list(zip(*[(x, (x + u) / 2, u) for x, u in col]))
        if min(max(a) - min(a) for a in anchors) > em * 0.5:
            return []
    cuts = []
    for col, next_col in zip(columns, columns[1:]):
        end = max(u for _, u in col)
        start = min(x for x, _ in next_col)
        if start - end < em * 0.55:
            return []
        cuts.append(round((end + start) / 2, 2))
    return cuts

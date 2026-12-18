"""Conservative, text-supported alternatives to inconsistent cell detections."""

from collections import defaultdict
from itertools import pairwise
from statistics import median

from .parse import inside, overlap, union
from .table_grid import MAX_COLUMN_EDGES


def _reconcile_edges(boxes, items, axis, rules):
    # Cluster only nearby edges. Do not collapse a real narrow cell or move a
    # text centre across a boundary. At most half a typical pitch of uncertainty.
    sizes = [b[axis + 2] - b[axis] for b in boxes]
    if min(sizes) <= 0:
        return
    limit = min(min(sizes), median(sizes) / 2)
    groups = []
    edges = sorted((b[i], k, i) for k, b in enumerate(boxes) for i in (axis, axis + 2))
    for edge in edges:
        if not groups or edge[0] - groups[-1][0][0] >= limit:
            groups.append([])
        groups[-1].append(edge)
    result = []
    for group in groups:
        low, high = group[0][0], group[-1][0]
        observed = [x for x in rules if low <= x <= high]
        if len(observed) > 1:
            return
        pos = observed[0] if observed else median(e[0] for e in group)
        # For staggered boundaries, clip the median to the whitespace
        # between text on either side. Never break the raw centre assignments.
        bounds = {axis: [], axis + 2: []}
        for _, k, i in group:
            bounds[i].extend(s["box"][axis : axis + 3 : 2] for s in items[k])
        if bounds[axis] and bounds[axis + 2]:
            left = max(u for x, u in bounds[axis + 2])
            right = min(x for x, u in bounds[axis])
            if left < right and not observed:
                pos = min(high, max(low, min(right, max(left, pos))))
        result.append(round(pos, 2))
    return result


def _slots(c):
    i, j, u, v = c
    return {(r, k) for r in range(i, u) for k in range(j, v)}


def reconcile(boxes, spans, rules, trace, local_rules=None):
    """Require one unambiguous cover and preserve original token ownership."""
    if len(boxes) < 4 or not spans:
        return
    items = [[s for s in spans if inside(s, b)] for b in boxes]
    xs, ys = [_reconcile_edges(boxes, items, i, rules[i]) for i in (0, 1)]
    if not (xs and ys and 3 <= len(xs) <= MAX_COLUMN_EDGES and 3 <= len(ys) <= 201):
        return
    if any(a >= b for edges in (xs, ys) for a, b in pairwise(edges)):
        return
    active = {}
    observed = {}
    clipped = set()
    owners = defaultdict(list)
    for k, (x, y, u, v) in enumerate(boxes):
        l, r = [min(range(len(xs)), key=lambda i: abs(xs[i] - a)) for a in (x, u)]
        t, b = [min(range(len(ys)), key=lambda j: abs(ys[j] - a)) for a in (y, v)]
        if t >= b or l >= r:
            return
        c = (t, l, b, r)
        rect = [xs[l], ys[t], xs[r], ys[b]]
        if items[k] != [s for s in spans if inside(s, rect)]:
            return
        if c in active:
            # If clustered edges already coincide, three *observed* common
            # sides and an identical nonempty payload certify one clipped box.
            if (
                c in clipped
                or not items[k]
                or items[k] != active[c]
                or sum(a != b for a, b in zip(observed[c], boxes[k])) != 1
            ):
                return
            clipped.add(c)
            continue
        active[c] = items[k]
        observed[c] = boxes[k]
        for slot in _slots(c):
            owners[slot].append(c)

    # A clipped duplicate and its full proposal may have the exact same
    # contents. Keep the full envelope only when part of it has no other
    # owner. A complete finer partition is an alternative, so do not guess.
    def split_by_rule(parent, child):
        # A line in a neighbouring column is not a separator in this cell.
        # Inspect only the competing cell and the half-pitches around its seam.
        t, l, b, r = parent
        rect = [xs[l], ys[t], xs[r], ys[b]]
        evidence = local_rules(rect) if local_rules else rules
        for i, (a, k) in enumerate(zip(parent, child)):
            if a == k:
                continue
            axis = 1 - i % 2
            edges = (xs, ys)[axis]
            lo = (edges[k - 1] + edges[k]) / 2
            hi = (edges[k] + edges[k + 1]) / 2
            return any(lo < pos < hi for pos in evidence[axis])
        return False

    removed = set()
    for competing in owners.values():
        if len(competing) < 2:
            continue
        if len(competing) != 2:
            return
        child, parent = sorted(competing, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
        if child in removed:
            continue
        if (
            sum(a != b for a, b in zip(parent, child)) != 1
            or not _slots(child) < _slots(parent)
            or not active[child]
            or active[child] != active[parent]
            or any(len(owners[p]) != 1 for p in _slots(parent) - _slots(child))
            or split_by_rule(parent, child)
        ):
            return
        removed.add(child)
    for c in removed:
        del active[c]

    inferred = []
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            if (i, j) in owners:
                continue
            # Infer only an interior cell surrounded by four independently
            # observed unit cells with aligned text. No empty or edge fills.
            near = [(i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j)]
            peers = [active.get((r, c, r + 1, c + 1)) for r, c in near]
            if not all(peers):
                return
            rect = [xs[j], ys[i], xs[j + 1], ys[i + 1]]
            hits = [s for s in spans if inside(s, rect)]
            if not hits or any(
                s.get("vertical") or overlap(s["box"], rect) < 0.9 for s in hits
            ):
                return
            for s in hits:
                x, y, u, v = s["box"]
                if not all(
                    any(max(y, h["box"][1]) < min(v, h["box"][3]) for h in side)
                    for side in peers[:2]
                ):
                    return
                if not all(
                    any(max(x, h["box"][0]) < min(u, h["box"][2]) for h in side)
                    for side in peers[2:]
                ):
                    return
            inferred.append((i, j, i + 1, j + 1))
    trace.update(
        clipped_duplicates=len(removed) + len(clipped), supported_gaps=len(inferred)
    )
    return xs, ys, sorted([*active, *inferred])


def _one_run(hits, boundary):
    """Reassemble a split, contiguous native line only with ink across the seam."""
    if not hits or any(
        s.get("vertical") or s.get("expr") or s.get("source") != "pdf" for s in hits
    ):
        return
    if len(hits) == 1:
        # A single wide OCR box or multiple space-separated values do not
        # establish that two adjacent cells belong together.
        if len(hits[0]["text"].split()) == 1:
            return hits[0]["box"]
        return
    line = hits[0].get("native_line")
    if line is None or any(
        s.get("native_line") != line or not s.get("size") for s in hits
    ):
        return
    if not any(s["box"][0] < boundary < s["box"][2] for s in hits):
        return
    for a, b in pairwise(hits):
        _, y, right, bottom = a["box"]
        left, top, u, v = b["box"]
        unit = min(a["size"], b["size"])
        if (
            abs(left - right) > unit / 6
            or right >= u
            or min(bottom, v) - max(y, top) < unit / 3
        ):
            return
    return union(hits)


def joint_labels(xs, ys, cells, spans, vertical_rules):
    """Restore a group value only with a confirmed merged header, repeated
    centred crossings and no competing cell content or vertical rule."""
    lookup = set(cells)
    support = defaultdict(list)
    for i, j, t, k in cells:
        if t != i + 1 or k != j + 1 or (i, k, t, k + 1) not in lookup:
            continue
        if not any(a < i and b == j and c <= i and d == k + 1 for a, b, c, d in cells):
            continue
        if any(xs[j] < v < xs[k + 1] for v in vertical_rules):
            continue
        rect = [xs[j], ys[i], xs[k + 1], ys[t]]
        hits = [s for s in spans if inside(s, rect)]
        run = _one_run(hits, xs[k])
        if run is None:
            continue
        x, y, u, v = run
        if (
            min(xs[k] - x, u - xs[k]) >= (u - x) / 3
            and abs(x + u - xs[j] - xs[k + 1]) <= v - y
            and overlap(run, rect) >= 0.8
        ):
            support[j].append(i)
    merges = []
    for j, rows in support.items():
        for i in rows:
            if i - 1 in rows or i + 1 in rows:
                merges.append((i, j, i + 1, j + 2))
    for i, j, t, k in merges:
        left, right = (i, j, t, j + 1), (i, j + 1, t, k)
        if left not in lookup or right not in lookup:
            return cells
        lookup.difference_update((left, right))
        lookup.add((i, j, t, k))
    return sorted(lookup)

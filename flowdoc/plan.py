"""Layout inference, evidence ownership and optional, explicitly supplied review hints."""

from __future__ import annotations

import re
from collections import Counter
from statistics import median

from .bands import layout_bands
from .content_guard import isolated_vectors, vector_panel
from .cell_model import model_tables
from .native_inline import restore_inline
from .parse import (
    detect_tables,
    inside,
    linestring,
    overlap,
    rounded,
    row_groups,
    union,
)
from .regions import formulas, graphics, more_tables
from .rescan import scan_columns
from .scan_details import diagram_rows, labelled_rows, option_panels, repair_ratio_bars
from .scan_regions import bind_choices, missed_diagrams, numeric_axes
from .scan_style import style_scan
from .semantic import LABEL


def mode(values, default):
    return Counter(values).most_common(1)[0][0] if values else default


def para(rows, width, left, body_size):
    box = union([s for g in rows for s in g])
    start = union(rows[0])
    sizes = [
        round(s["size"] * 2) / 2 for row in rows for s in row for _ in s["text"].strip()
    ]
    size = mode(sizes, body_size)
    # Tall OCR boxes straddling stacked fractions can turn body text into a heading.
    inline_sizes = [
        s["size"] for row in rows for s in row if s.get("method") == "inline"
    ]
    if inline_sizes and size > body_size * 1.45 and size > median(inline_sizes) * 1.45:
        size = max(body_size, round(median(inline_sizes) * 2) / 2)
    first = linestring(rows[0])
    ratio = sum(len(s["text"]) for row in rows for s in row if s.get("bold")) / max(
        1, len(sizes)
    )
    ocr = any(s["source"] == "ocr" for row in rows for s in row)
    heading = len(rows) == 1 and (
        size > body_size * (1.45 if ocr else 1.09) or ratio > 0.7
    )
    # Captions require the detector's region evidence, not the first words.
    kind = "heading" if heading else "body"
    runs = []
    for i, row in enumerate(rows):
        y = median(
            s["y"] for s in row if s["size"] >= max(v["size"] for v in row) * 0.85
        )
        last = None
        for s in row:
            t = s["text"].replace("\u00ad", "-")
            vert = (
                0
                if s["size"] > 0.84 * size
                else (1 if s["y"] < y - 1 else -1 if s["y"] > y + 0.7 else 0)
            )
            attrs = dict(
                expr=s.get("expr"),
                system=s.get("system"),
                display=(bool(s.get("latex")) and s.get("method") != "inline")
                or s.get("method") in ("plain_agreement", "numbered_slots"),
                bold=s.get("bold", False),
                italic=s.get("italic", False),
                color=s.get("color", 0),
                pos=vert,
            )
            if last:
                gap = s["box"][0] - last["box"][2]
                if (
                    gap > size * 0.155
                    and not t.startswith(" ")
                    and not runs[-1]["text"].endswith(" ")
                ):
                    t = ("　　" if ocr and gap > size * 4 else " ") + t
            elif runs:
                a = runs[-1]["text"]
                if (
                    a
                    and t
                    and re.match("[a-zA-Z0-9]", t)
                    and re.search(r"[a-zA-Z0-9.,;:?!\]\)]$", a)
                ):
                    t = " " + t
            if s.get("blank_rules"):
                pos = 0
                for rule in s["blank_rules"]:
                    lo, hi = rule["range"]
                    mark = s["text"][lo:hi]
                    symbol_at = t.find(mark, pos)
                    if symbol_at < 0:
                        continue
                    if symbol_at > pos:
                        runs.append(dict(attrs, text=t[pos:symbol_at]))
                    field_width = rule["box"][2] - rule["box"][0]
                    pad = max(0, (field_width - s["size"]) / 2)
                    if pad:
                        runs.append(
                            dict(attrs, text="　", field_width=pad, underline=True)
                        )
                    runs.append(dict(attrs, text=mark, underline=True))
                    if pad:
                        runs.append(
                            dict(attrs, text="　", field_width=pad, underline=True)
                        )
                    pos = symbol_at + len(mark)
                if pos < len(t):
                    runs.append(dict(attrs, text=t[pos:]))
            elif s.get("method") == "inline_tokens":
                # The gap belongs to this line, outside the equation itself.
                if len(t) > len(s["text"]):
                    runs.append(dict(attrs, text=t[: len(t) - len(s["text"])]))
                for part in s["parts"]:
                    runs.append(
                        {**attrs, **part, "text": part["text"].replace("\u00ad", "-")}
                    )
            elif s.get("method") in (
                "mixed_powers",
                "inline_algebra",
                "answer_line",
                "form_symbols",
            ):
                for part in s["parts"]:
                    runs.append(dict(attrs, **part))
            elif s.get("method") == "worked_math" and (s.get("lead") or s.get("trail")):
                if s["lead"]:
                    runs.append(dict(attrs, text=s["lead"], expr=None, system=None))
                runs.append(dict(attrs, text=s["expr"]))
                if s["trail"]:
                    runs.append(dict(attrs, text=s["trail"], expr=None, system=None))
            elif s.get("method") == "prose_slots":
                for j, part in enumerate(re.split(r"(\(▲\)[①-⑳])", t)):
                    if part:
                        runs.append(
                            dict(attrs, text=part, expr=part if j % 2 else None)
                        )
            elif s.get("method") == "numbered_slots":
                for part in attrs["expr"].split("　　"):
                    runs.append(dict(attrs, text=part, expr=part))
            elif (
                runs
                and not runs[-1].get("icon")
                and not runs[-1].get("underline")
                and not attrs["expr"]
                and all(runs[-1][k] == v for k, v in attrs.items())
            ):
                runs[-1]["text"] += t
            else:
                runs.append(dict(text=t, **attrs))
            last = s
    for r in runs:
        r["text"] = re.sub(r"[ \u00a0]+", " ", r["text"])
    dx = start[0] - left
    center = (
        len(rows) == 1
        and abs((start[0] + start[2]) / 2 - left - width / 2) < width * 0.065
        and dx > width * 0.08
    )
    cjk = bool(re.search("[\u3400-\u9fff]", first))
    indent = min(dx, size * 2) if size * 0.75 < dx < size * 3 and not center else 0
    if len(rows) > 1:
        leading = median(b[0]["y"] - a[0]["y"] for a, b in zip(rows, rows[1:]))
    else:
        leading = size * (1.22 if ocr else 1.45 if cjk else 1.19)
    return dict(
        kind="p",
        box=box,
        role=kind,
        size=size,
        bold=heading,
        heading_level=1 if size >= body_size * 1.4 else 2,
        indent=round(indent, 2),
        align="center" if center else "justify" if len(rows) > 1 else "left",
        leading=round(min(max(leading, size * 1.12), size * 1.72), 2),
        ids=[s["id"] for g in rows for s in g],
        runs=runs,
        lines=len(rows),
    )


def paragraphs(spans, width, body):
    if not spans:
        return []
    # Keep words from other columns out of the baseline clustering step.
    rows = row_groups(spans)
    left = min(s["box"][0] for s in spans)
    grouped = []
    for row in rows:
        box = union(row)
        text = linestring(row)
        new = not grouped
        if grouped:
            prev = grouped[-1][-1]
            pre = union(prev)
            old = max(s["size"] for s in prev)
            size = max(s["size"] for s in row)
            dy = median(s["y"] for s in row) - median(s["y"] for s in prev)
            x = box[0] - left
            first = bool(LABEL.match(text))
            new = (
                dy > max(old, size) * 1.87
                or abs(size - old) > 0.08 * body
                or first
                or pre[2] < left + width * 0.80
                or (
                    x > size * 0.86
                    and pre[0] < left + size * 0.5
                    and x < size * 3.3
                    and not re.match(r"^\[\d+\]", linestring(grouped[-1][0]))
                )
                or any(s["source"] == "ocr" for s in row + prev)
                or (
                    all(s.get("bold") for s in prev)
                    and not all(s.get("bold") for s in row)
                )
            )
        if new:
            grouped.append([])
        grouped[-1].append(row)
    return [para(group, width, left, body) for group in grouped]


def automatic_bands(spans, objects, w, h, scan):
    """Estimate gutters by low occupancy over central strips. Split off spanning title/table bands."""
    boxes = [s["box"] for s in spans if not s.get("vertical")] + [
        o["box"] for o in objects
    ]
    if not boxes:
        return [[h, [w]]]
    # OCR tiles are an inference detail. A tile boundary does not prove
    # that the page has two columns. Measure actual crossing spans below.
    em = median(
        [s["size"] for s in spans if s.get("size", 0) > 0]
        or [b[3] - b[1] for b in boxes]
    )
    if em <= 0 or w <= 0:
        return [[h, [w]]]
    # Project ink onto x. Only extended, nearly empty strips *between*
    # columns with sustained, simultaneous vertical support can be gutters.
    # Discrete edge events keep the search independent of PDF resolution.
    events = Counter()
    for x, y, u, v in boxes:
        events[x] += v - y
        events[u] -= v - y
    strips = []
    active = 0
    edges = sorted(events)
    for a, b in zip(edges, edges[1:]):
        active += events[a]
        if active > h * 0.14:
            continue
        if strips and strips[-1][1] == a:
            strips[-1][1] = b
        else:
            strips.append([a, b])
    cuts = []
    for a, b in strips:
        if a == edges[0] or b == edges[-1] or b - a < 0.8 * em:
            continue
        x = (a + b) / 2
        if min(x, w - x) < 4 * em:
            continue
        cuts.append(x)
    if not cuts or any(v - u < 4 * em for u, v in zip(cuts, cuts[1:])):
        return [[h, [w]]]
    groups = [[] for _ in range(len(cuts) + 1)]
    wide = []
    for b in boxes:
        if any(b[0] < x < b[2] for x in cuts):
            wide.append(b)
        else:
            groups[sum(b[0] >= x for x in cuts)].append(b)
    if any(not group for group in groups):
        return [[h, [w]]]

    def coverage(group):
        total = end = 0
        for b in sorted(group, key=lambda box: box[1]):
            total += max(0, b[3] - max(end, b[1]))
            end = max(end, b[3])
        return total

    heights = [coverage(group) for group in groups]
    if min(heights) < h * 0.25 or coverage(wide) > min(heights) * 0.60:
        return [[h, [w]]]
    for a, b in zip(groups, groups[1:]):
        shared = coverage(a) + coverage(b) - coverage(a + b)
        if shared < min(coverage(a), coverage(b)) * 0.3:
            return [[h, [w]]]
    runs = []
    for b in sorted(wide, key=lambda a: a[1]):
        if runs and b[1] < runs[-1][1] + 2 * em:
            runs[-1][1] = max(b[3], runs[-1][1])
        else:
            runs.append([b[1], b[3]])
    result = []
    y = 0
    for top, bottom in runs:
        if top - y > 2 * em and any(y < (b[1] + b[3]) / 2 < top for b in boxes):
            result.append([top, cuts + [w]])
        y = min(h, bottom)
        result.append([y, [w]])
    if h - y > 2 * em or not result:
        result.append([h, cuts + [w]])
    result[-1][0] = h
    return result


def pictures(page, images, spans, tables, issues):
    result = []
    for b in images:
        if any(overlap(b, t["box"]) > 0.85 for t in tables):
            issues.append(dict(page=page.number + 1, code="image_in_table", box=b))
        if overlap(page.rect, b) > 0.58:
            issues.append(dict(page=page.number + 1, code="background_or_mixed", box=b))
            continue
        if any(overlap(b, o) > 0.95 for o in result):
            continue
        result.append(b)
    # Only independent graphic clusters. Never rasterize a paragraph or a whole page.
    if not images:
        for b in page.cluster_drawings(x_tolerance=4, y_tolerance=4):
            if b.width < 36 or b.height < 25 or overlap(page.rect, b) > 0.4:
                continue
            if any(overlap(b, t["box"]) > 0.15 for t in tables):
                continue
            if any(inside(s, b) and len(s["text"]) > 15 for s in spans):
                continue
            result.append(rounded(b))
    return result


def table_styles(tables, spans):
    """Use text insets and font evidence, never row or column index as emphasis."""
    lookup = {s["id"]: s for s in spans}
    for table in tables:
        edges = [table["box"][0]]
        for width in table["widths"]:
            edges.append(edges[-1] + width)
        for cell in table["cells"]:
            items = [lookup[k] for k in cell["ids"] if k in lookup]
            if not items:
                continue
            cell["bold"] = all(s.get("bold", False) for s in items)
            if cell.get("align"):
                continue
            # A cell re-read may return a full-cell box. Use the original
            # token boxes for the alignment when they remain available.
            ink = []
            for item in items:
                initial = item.get("initial")
                if (
                    initial
                    and isinstance(initial, list)
                    and all(isinstance(t, dict) and t.get("box") for t in initial)
                ):
                    ink.extend(initial)
                else:
                    ink.append(item)
            x, _, u, _ = union(ink)
            j = cell["c"]
            left = x - edges[j]
            right = edges[j + cell["cs"]] - u
            tolerance = table["size"] * 0.45
            if min(left, right) < -tolerance:
                continue
            if abs(left - right) <= tolerance:
                if min(left, right) > tolerance:
                    cell["align"] = "center"
            else:
                cell["align"] = "left" if left < right else "right"


def vertical_tracks(spans):
    """Keep fragments of a single vertical line together in source order."""
    tracks = []
    for s in spans:
        if not s["vertical"]:
            continue
        a, b, c, d = s["box"]
        for track in tracks:
            x, _, u, _ = track[0]["box"]
            if min(u, c) - max(x, a) > 0.5 * min(u - x, c - a):
                track.append(s)
                break
        else:
            tracks.append([s])
    return tracks


def marginal_track(track, horizontal, width, height):
    """A narrow side note must be completely outside the horizontal text flow."""
    if not horizontal:
        return False
    a, b, c, d = union(track)
    em = median(s["size"] for s in horizontal)
    if (
        not em
        or min(a, width - c) > width * 0.15
        or d - b >= height * 0.6
        or c - a > em * 2
        or median(s["size"] for s in track) > em
    ):
        return False
    peers = [s for s in horizontal if s["box"][1] < d and s["box"][3] > b]
    if len(peers) < 3:
        return False
    left, _, right, _ = union(peers)
    if right - left <= width * 0.4 or (c >= left and a <= right):
        return False
    # All rows must clear the track, but a single hanging indent should
    # not turn a gutter into a body block. Measure the typical row edge.
    rows = row_groups(peers)
    if len(rows) < 3:
        return False
    clearances = [
        row[0]["box"][0] - c if c < left else a - max(s["box"][2] for s in row)
        for row in rows
    ]
    return median(clearances) > em


def plan(
    page,
    spans,
    images,
    scan,
    hints,
    issues,
    layout=(),
    models=None,
    *,
    isolated_codes=(),
    ocr=None,
):
    w, h = page.rect.width, page.rect.height
    body = mode(
        [round(s["size"] * 2) / 2 for s in spans for _ in s["text"] if s["size"] > 0],
        10,
    )
    figs = hints.get("figures", [])
    vector_boxes = (
        isolated_vectors(page, spans, layout) if scan and models and not hints else []
    )
    if vector_boxes:
        # A single row of separately bounded illustrations, no body text.
        panel = vector_panel(vector_boxes, spans)
        x, y, u, v = panel["box"]
        left, right = max(1, x), max(1, w - u)
        top = max(1, y - body)
        issues.append(
            dict(
                code="vector_graphics", page=page.number + 1, regions=len(vector_boxes)
            )
        )
        return dict(
            number=page.number + 1,
            width=w,
            height=h,
            source=spans,
            scan=True,
            sections=[
                dict(
                    columns=[dict(width=w - left - right, blocks=[panel])], gap=0, top=0
                )
            ],
            header="",
            header_ids=[],
            footer="",
            footer_ids=[],
            style="normal",
            margins=[left, top, right, max(1, h - v - body)],
            scale=[1, 1],
            spacing={},
            isolated_graphics=True,
        )
    if layout and "figures" not in hints:
        figs = graphics(page, layout, spans, images, issues)
    tabs = detect_tables(page, spans, figs, issues) if not scan else []
    layers = []
    if scan and models and not hints:
        from .scan_grid import layered_tables, ruled_tables

        layers = layered_tables(page, layout, spans, figs, tabs, issues)
    codes = []
    if scan and not hints:
        from .scan_codes import discover

        for rect in isolated_codes or discover(page, spans, layout):
            intersect = [
                r for r in figs if max(overlap(rect, r), overlap(r, rect)) > 0.1
            ]
            if any(min(overlap(rect, r), overlap(r, rect)) < 0.65 for r in intersect):
                continue
            if any(overlap(t["box"], rect) for t in tabs + layers):
                continue
            for r in intersect:
                figs.remove(r)
            figs.append(rect)
            codes.append(rect)
            issues.append(
                dict(code="source_code_graphic", box=rect, page=page.number + 1)
            )
    labels = [sid for layer in layers for sid in layer["ids"]]
    if models:
        model_tables(
            page, layout, spans, tabs, figs, models, issues, exclude=labels, ocr=ocr
        )
    if scan and models and not hints:
        ruled_tables(page, layout, spans, tabs, figs, issues, labels)
    if layout:
        table_spans = [s for s in spans if s["id"] not in labels] if labels else spans
        more_tables(page, layout, table_spans, tabs, figs, issues)
    if tabs and not hints:
        table_styles(tabs, spans)
    confirmed = []
    if models and scan:
        protected = (
            figs
            + [b["box"] for b in tabs]
            + [d["box"] for d in layout if d["type"] in ("table", "display_formula")]
        )
        for r in numeric_axes(page, spans, protected, body):
            figs.append(r)
            protected.append(r)
            issues.append(dict(page=page.number + 1, code="number_line", box=r))
        for r in missed_diagrams(page, layout, spans, protected):
            figs.append(r)
            protected.append(r)
            confirmed.append(r)
            issues.append(dict(page=page.number + 1, code="diagram_recovered", box=r))
        figs.extend(repair_ratio_bars(page, spans, protected, models, issues, body))
        diagram_rows(page, layout, spans, figs, models, issues, body)
    if "figures" not in hints and not layout:
        figs = codes + [
            r
            for r in pictures(page, images, spans, tabs, issues)
            if not any(overlap(r, box) for box in codes)
        ]
    objects = tabs[:]
    claimed = {sid for t in tabs for sid in t["ids"]}
    claimed.update(labels)
    for r in figs:
        if (
            r not in codes
            and "figures" not in hints
            and (
                overlap(page.rect, r) > 0.5
                or (
                    r not in confirmed
                    and any(len(s["text"]) > 32 and inside(s, r) for s in spans)
                )
            )
        ):
            issues.append(dict(page=page.number + 1, code="graphic_conflict", box=r))
            continue
        if r not in codes and overlap(page.rect, r) > 0.50:
            raise ValueError("Whole-page figure forbidden")
        embedded = [s for s in spans if inside(s, r) and s["id"] not in claimed]
        if any(len(s["text"]) > 60 for s in embedded):
            raise ValueError(f"Figure covers body text on page {page.number + 1}: {r}")
        ids = [s["id"] for s in embedded]
        claimed.update(ids)
        objects.append(
            dict(
                kind="figure",
                box=r,
                ids=ids,
                alt=linestring(embedded)[:1024],
                **({"source_code": True} if r in codes else {}),
            )
        )
    for r, math in hints.get("equations", []):
        ids = [s["id"] for s in spans if inside(s, r) and s["id"] not in claimed]
        if not ids:
            raise ValueError("Equation review has no source")
        claimed.update(ids)
        objects.append(dict(kind="math", box=r, ids=ids, expr=math))
    if layout:
        formulas(page, layout, spans, claimed, objects, issues)
    if models and scan:
        bind_choices(page, spans, objects, claimed, models, issues)
        option_panels(layout, spans, claimed, objects, issues, body, para)
    if models and not scan and not hints:
        restore_inline(layout, spans, claimed, objects)
    rest = [s for s in spans if s["id"] not in claimed]
    headboxes = [
        d["box"]
        for d in layout
        if d["type"] == "header" and d["box"][3] < h * 0.15 and d["score"] > 0.78
    ]
    head = [s for s in rest if any(inside(s, r) for r in headboxes)]
    rest = [s for s in rest if s not in head]
    side = hints.get("sides", [0, w])
    footboxes = [
        d["box"]
        for d in layout
        if (
            d["type"] == "footer"
            or d["type"] == "aside_text"
            and (d["box"][2] < w * 0.09 or d["box"][0] > w * 0.91)
            or d["type"] == "number"
            and d["box"][1] > h * 0.84
        )
        and d["score"] > 0.65
    ]
    foot = [
        s
        for s in rest
        if (hints and s["vertical"])
        or s["box"][2] < side[0]
        or s["box"][0] > side[1]
        or any(inside(s, r) for r in footboxes)
        or (
            scan
            and models
            and s["box"][1] > h * 0.9
            and len(s["text"]) <= 18
            and any(
                overlap(r, s["box"]) > 0.70 and overlap(s["box"], r) > 0.12
                for r in footboxes
            )
        )
    ]
    # An orientation is not a page role. Only detector evidence or explicit
    # review hints justify moving a side note into the footer.
    rest = [s for s in rest if s not in foot]
    if not hints:
        # Marginalia need independent lateral separation; a vertical
        # direction by itself never establishes a page role.
        tracks = vertical_tracks(rest)
        if tracks:
            rest = [s for s in rest if not s["vertical"]]
            for group in tracks:
                if marginal_track(group, rest, w, h):
                    foot.extend(group)
                    issues.append(
                        dict(code="margin_note", page=page.number + 1, box=union(group))
                    )
                    continue
                block = para([group], w, group[0]["box"][0], body)
                block.update(
                    method="vertical_fallback",
                    role="body",
                    bold=all(s.get("bold") for s in group),
                )
                objects.append(block)
                issues.append(
                    dict(
                        code="vertical_flow_review",
                        page=page.number + 1,
                        count=len(group),
                    )
                )
    left, top, right, bottom = hints.get(
        "margins", [w * 0.075, h * 0.065, w * 0.075, h * 0.06]
    )
    if not hints and (rest or objects):
        a, b, c, d = union(rest + objects)
        left = min(w * 0.12, max(6, a - 2))
        right = min(w * 0.12, max(6, w - c - 2))
        top = min(h * 0.105, max(6, b - 5))
        bottom = min(h * 0.08, max(8, h - d - 9))
    sections = []
    gap = hints.get("gap", 15)
    bands = hints.get("bands")
    if models and scan:
        bands = scan_columns(layout, w, h)
        # Full-page cuts must not sever a spanning title, table or image.
        if bands and any(
            item["box"][0] + body * 0.25 < cut < item["box"][2] - body * 0.25
            for _, cuts, *_ in bands
            for cut in cuts[:-1]
            for item in rest + objects
        ):
            bands = None
    if not bands and layout and not scan:
        bands = layout_bands(layout, objects, w, h, left, right, gap)
    if not bands:
        bands = automatic_bands(rest, objects, w, h, scan)
    prev = 0
    for end, columns, *extra in bands:
        if not hints and not extra and len(columns) > 1:
            # Carry measured unequal column widths through to Word.
            edges = [left - gap / 2] + columns[:-1] + [w - right + gap / 2]
            widths = [v - u - gap for u, v in zip(edges, edges[1:])]
            if min(widths) > body * 2:
                extra = [widths]
            elif min(widths) <= 0:
                columns = [w]
        start = 0
        cells = []
        for i, cut in enumerate(columns):
            rect = (
                start if start else -1e6,
                prev if prev else -1e6,
                cut if i < len(columns) - 1 else 1e6,
                end if end != bands[-1][0] else 1e6,
            )
            col = [s for s in rest if inside(s, rect)]
            queue = [o for o in objects if inside(o, rect)]
            width = (
                extra[0][i]
                if extra
                else ((w - left - right - gap * (len(columns) - 1)) / len(columns))
            )
            if models and scan:
                labelled_rows(col, queue, width, body, para)
                if any(v.get("math_evidence") for v in col):
                    from .vl_math import align_partners

                    align_partners(col, queue)
                for n in sorted(
                    {v["exercise_row"] for v in col if "exercise_row" in v}
                ):
                    group = sorted(
                        [v for v in col if v.get("exercise_row") == n],
                        key=lambda v: v["box"][0],
                    )
                    if len(group) < 2:
                        continue
                    entries = []
                    for v in group:
                        p = para([[v]], width, v["box"][0], body)
                        p.update(role="body", bold=False, indent=0, align="left")
                        entries.append([p])
                        col.remove(v)
                    edges = [group[0]["box"][0]] + [v["box"][0] for v in group[1:]]
                    edges.append(edges[0] + width)
                    queue.append(
                        dict(
                            kind="panel",
                            box=union(group),
                            rows=[entries],
                            ids=[v["id"] for v in group],
                            widths=[
                                max(
                                    edges[i + 1] - edges[i],
                                    b["box"][2] - b["box"][0] + 6,
                                )
                                for i, b in enumerate(group)
                            ],
                            method="exercise_row",
                        )
                    )
            blocks = []
            pending = []
            for item in sorted(col + queue, key=lambda s: s["box"][1]):
                if "kind" not in item:
                    pending.append(item)
                else:
                    blocks.extend(paragraphs(pending, width, body))
                    pending = []
                    blocks.append(item)
            blocks.extend(paragraphs(pending, width, body))
            blocks.sort(key=lambda a: a["box"][1])
            for block in blocks:
                if block["kind"] != "p":
                    continue
                for d in layout:
                    if d["score"] > 0.78 and overlap(block["box"], d["box"]) > 0.66:
                        if d["type"] in ("doc_title", "paragraph_title"):
                            block.update(role="heading", bold=True)
                        if d["type"] == "figure_title":
                            block.update(role="caption")
            if len(sections) in hints.get("center_bands", ()):
                for obj in blocks:
                    if obj["kind"] == "p":
                        obj.update(
                            align="center", indent=0, bold=bool(obj["runs"][0]["bold"])
                        )
            cells.append(dict(width=round(width, 2), blocks=blocks))
            start = cut
        if any(cell["blocks"] for cell in cells):
            sections.append(dict(columns=cells, gap=gap, top=prev))
        prev = end
    if scan and models and not hints:
        margin = style_scan(page, sections, spans, layout, issues)
        if margin:
            left, right = [max(6, value) for value in margin]
    footer_parts = [
        linestring([s]) for s in foot if s["text"].strip() and not s.get("vertical")
    ]
    footer_parts.extend(
        "".join(linestring([s]) for s in group) for group in vertical_tracks(foot)
    )
    footer = "   ".join(footer_parts)
    header = "\n".join(linestring(row) for row in row_groups(head))
    if header:
        top = max(top, 15 + 10 * len(header.splitlines()))
    ids = [
        sid
        for sec in sections
        for c in sec["columns"]
        for b in c["blocks"]
        for sid in b["ids"]
    ] + [s["id"] for s in foot]
    ids.extend(s["id"] for s in head)
    ids.extend(labels)
    if Counter(ids) != Counter(s["id"] for s in spans):
        raise ValueError(
            f"Not all evidence is owned exactly once on page {page.number + 1}"
        )
    return dict(
        number=page.number + 1,
        width=w,
        height=h,
        margins=[left, top, right, bottom],
        sections=sections,
        scan_layers=layers,
        header=header,
        header_ids=[s["id"] for s in head],
        footer=footer,
        footer_ids=[s["id"] for s in foot],
        source=spans,
        scan=scan,
        style=hints.get("style", "normal"),
        scale=hints.get("scale", [1, 1] if hints else [0.96, 0.95]),
        spacing=hints.get("spacing", {}),
    )

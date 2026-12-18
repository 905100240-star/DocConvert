"""Transfer measurements from scanned lines to editable Word flow geometry."""

import re
from statistics import median

import pymupdf as fitz

from .inline_icons import inline_icons
from .parse import union
from .placement import leaves
from .plan import para
from .semantic import caption_rows, paragraphs
from .write import scan_neighbors


def content(b):
    return "".join(r["text"] for r in b.get("runs", []))


def bounds(items):
    x, t, u, v = union(items)
    return x, u


def snap(values, tol):
    """Snap noisy OCR coordinates to the median of each nearby cluster."""
    groups = []
    for x in sorted(values):
        if not groups or x - groups[-1][0] > tol:
            groups.append([])
        groups[-1].append(x)
    return {x: median(group) for group in groups for x in group}


def column_geometry(pg, band):
    cols = band["columns"]
    l, t, r, b = pg["margins"]
    w, h = pg["width"], pg["height"]
    if len(cols) > 1:
        areas = []
        for c in cols:
            main = [
                v
                for v in c["blocks"]
                if v["box"][1] < h * 0.92
                and (v["kind"] != "p" or len(content(v).strip()) >= 2)
            ]
            # Even a column containing only short labels needs a left
            # origin. In that case keep the planner's widths for all columns.
            if not main:
                break
            areas.append(bounds(main))
        if len(areas) == len(cols) and all(
            y - x > c["width"] * 0.57 for (x, y), c in zip(areas, cols)
        ):
            origins = [max(6, x - 1.5) for x, y in areas]
            last = min(w - 6, areas[-1][1] + 3)
            gap = max(
                6,
                min(
                    24,
                    min(bx - ay for (_, ay), (bx, _) in zip(areas, areas[1:])) * 0.75,
                ),
            )
            widths = [v - u - gap for u, v in zip(origins, origins[1:])] + [
                last - origins[-1]
            ]
            if min(widths) > 0.63 * max(widths):
                band["gap"] = round(gap, 2)
                pg["margins"][0] = l = round(origins[0], 2)
                pg["margins"][2] = round(w - last, 2)
                for c, size in zip(cols, widths):
                    c["width"] = round(size, 2)
    for c in cols:
        c["left"] = round(l, 2)
        l += c["width"] + band["gap"]


def text_units(text):
    return sum(
        0.25
        if ch.isspace() and ch != "　"
        else 0.31
        if ch in ".,;:!'ilI()|"
        else 0.53
        if ch.isascii()
        else 1
        for ch in text
    )


def split_line(b, lookup, em, width):
    """Use explicit tab stops for separated fragments, whole cells for tall maths."""
    if b.get("lines") != 1 or b.get("method") or not 2 <= len(b["ids"]) <= 15:
        return b
    items = [lookup[k] for k in b["ids"]]
    if any(
        v.get("method")
        in (
            "mixed_powers",
            "prose_slots",
            "numbered_slots",
            "worked_math",
            "form_symbols",
            "scan_blank",
        )
        for v in items
    ):
        return b
    if any(s["box"][0] >= t["box"][0] for s, t in zip(items, items[1:])):
        return b
    groups = []
    for s in items:
        if not groups:
            groups.append([s])
            continue
        prev = groups[-1][-1]
        space = s["box"][0] - prev["box"][2]
        new_label = re.match(r"^(?:[^\W\d_][.．、]|[(（]\d+[)）])", s["text"].lstrip())
        if (
            space > em * 1.5
            or (new_label and space > em * 0.16)
            or (prev.get("expr") and s.get("expr") and space > em * 0.75)
        ):
            groups.append([])
        groups[-1].append(s)
    if len(groups) < 2 or len(groups) > 8:
        return b
    starts = [g[0]["box"][0] for g in groups]
    if min(y - x for x, y in zip(starts, starts[1:])) < 2.1 * em:
        return b
    cells = [para([g], width, g[0]["box"][0], em) for g in groups]
    if "".join("".join(content(c) for c in cells).split()) != "".join(
        content(b).split()
    ):
        return b
    for p in cells:
        p.update(role=b["role"], align="left", indent=0, bold=b["bold"])
    if any(s.get("expr") for s in items):
        # Short adjacent inline expressions stay in one paragraph when the
        # available cells are narrower than a readable formula.
        for p, q in zip(cells, cells[1:]):
            need = sum(
                0.67
                * em
                * len(
                    re.sub(
                        r"\[([^/]+)/([^]]+)\]",
                        lambda m: max(m[1], m[2], key=len),
                        r["expr"],
                    )
                )
                if r.get("expr")
                else text_units(r["text"]) * em
                for r in p["runs"]
            )
            if need > q["box"][0] - p["box"][0] - 2:
                # LibreOffice can substitute its own fixed symbol font.
                # Keep wide mixed expressions on one line using available margins.
                b["wide_math"] = True
                return b
        return dict(
            kind="panel",
            ids=b["ids"],
            box=b["box"],
            method="formula_grid",
            widths=[1] * len(cells),
            rows=[[[p] for p in cells]],
        )
    b["parts_x"] = starts
    b["runs"] = []
    for i, part in enumerate(cells):
        if i:
            b["runs"].append(dict(text="\t"))
        b["runs"].extend(part["runs"])
    # Joined OCR boxes sometimes contain the final two short options. Infer
    # only their tab position from the measured pitch, never the option text.
    if len(starts) >= 3 and all(
        re.match(r"^[^\W\d_][.．:、]", content(p)) for p in cells
    ):
        pitch = median(v - u for u, v in zip(starts, starts[1:]))
        tail = cells[-1]["runs"]
        if len(tail) == 1 and all(
            abs(v - u - pitch) < em for u, v in zip(starts, starts[1:])
        ):
            match = re.search(r"([^\W\d_])[.．:、]", tail[0]["text"][1:])
            if (
                match
                and all(
                    ord(content(b)[0]) == ord(content(a)[0]) + 1
                    for a, b in zip(cells, cells[1:])
                )
                and ord(match[1]) == ord(tail[0]["text"][0]) + 1
                and starts[-1] + pitch < starts[0] + width - 2 * em
            ):
                t = tail[0]["text"]
                at = match.start() + 1
                if min(at, len(t) - at) > 2:
                    tail[0]["text"] = t[:at].rstrip()
                    b["runs"].extend([dict(text="\t"), dict(tail[0], text=t[at:])])
                    starts.append(starts[-1] + pitch)
    return b


def line_style(b, left, width, em, scale):
    x, y, u, v = b["box"]
    if b.get("method") == "flow_body":
        return
    if b["kind"] == "figure":
        target = x - left
        if b.get("choice"):
            target = min(target, b["choice"]["box"][0] - left)
        b["offset"] = round(max(0, min(target, width - (u - x))), 2)
        return
    if b["kind"] != "p":
        return
    if b.get("method") == "inline_icons":
        b.update(
            align="left", indent=0, offset=round(max(0, x - left), 2), leading=v - y
        )
        return
    text = content(b)
    size = b["size"]
    height = v - y
    label = b.get("method") == "fields"
    if label:
        b.update(align="left", indent=0, offset=round(max(0, x - left), 2))
        return
    is_title = b["role"] == "heading" and b.get("bold")
    # Balance of both margins is invariant to page translation, zoom
    # and a heading's vertical position within its own column.
    inset_left, inset_right = x - left, left + width - u
    centered = min(inset_left, inset_right) > 0 and abs(inset_left - inset_right) < min(
        em, width * 0.1
    )
    math = any(r.get("expr") for r in b["runs"])
    if not math:
        shade = any(r.get("shade") for r in b["runs"])
        if (shade or is_title) and text_units(text) > 6 and u - x > width * 0.55:
            size = min(
                max(size, (u - x) / text_units(text) / scale),
                max(em * 1.4, size * 1.32),
            )
        elif not is_title and not b.get("rule") and len(text) >= 4:
            size = min(1.15 * em, max(0.93 * em, size))
            if len(re.findall("[一-鿿]", text)) >= 6 and "\t" not in text:
                est = (u - x) / max(1, text_units(text))
                size = 0.4 * size + 0.6 * min(1.15 * em, max(0.88 * em, est))
        if size > 1.56 * em and height < em * 1.4:
            size = em
            b.update(role="body", bold=False)
    else:
        size = min(size, em * 1.14)
    center = (
        centered
        and not math
        and (
            is_title
            or b.get("rule")
            or any(r.get("shade") for r in b["runs"])
            or (b["align"] == "center" and min(inset_left, inset_right) >= em)
        )
    )
    offset = (
        0 if center else min(max(0, b.get("start_x", x) - left), max(0, width - 2 * em))
    )
    if b.get("wide_math"):
        offset = 0
        center = False
    if b.get("parts_x"):
        start = b["parts_x"]
        tabs = [a - left for a in start[1:]]
        center = False
        offset = max(0, start[0] - left)
        b["tabs"] = [round(v, 2) for v in tabs]
        parts = text.split("\t")
        if len(parts) == len(start):
            limits = [
                (b - a - 1) / max(text_units(t), 1)
                for a, b, t in zip(start, start[1:] + [left + width], parts)
            ]
            size = min(size, max(0.78 * em, min(limits) / scale))
    elif not math:
        available = width - offset
        if text_units(text) > 3:
            size = min(
                size, max(0.74 * em, (available - 1) / text_units(text) / scale - 0.12)
            )
    if b.get("reverse_text") and not math and not b.get("tabs") and height > em * 2:
        # Display typography may exceed the OCR body's size cap. Bound the
        # expansion by both the observed glyph height and available advance.
        from .scan_style import cells

        advance = min(u - x, width - offset) / max(1, cells(text))
        size = max(size, min(height / 1.3, advance / scale))
    b.update(
        size=round(size, 2),
        indent=0,
        offset=round(offset, 2),
        align="center" if center else "left",
        leading=round(
            size * 1.19 if not is_title else max(size * 1.22, height * 1.05), 2
        ),
    )


def keep_edges(b, left, width, em, scale):
    """Reserve the original gutter in each cell instead of distributing it evenly."""
    if len(b["rows"]) != 1 or not all(b["rows"][0]):
        return
    cells = b["rows"][0]
    spans = [bounds(c) for c in cells]
    xs = [
        min(x, min((v["choice"]["box"][0] for v in c if v.get("choice")), default=x))
        for c, (x, _) in zip(cells, spans)
    ]
    if any(y - x < em * 0.5 for x, y in zip(xs, xs[1:])):
        return
    boundaries = [left] + xs[1:] + [left + width]
    if min(y - x for x, y in zip(boundaries, boundaries[1:])) < 0.72 * em:
        return
    b["widths"] = [round(y - x, 2) for x, y in zip(boundaries, boundaries[1:])]
    b["placed"] = True
    for i, cell in enumerate(cells):
        start = boundaries[i]
        w = b["widths"][i]
        for v in cell:
            line_style(v, start, w, em, scale)
            if v["kind"] == "figure":
                v["width"] = min(w - 0.4, v.get("width", v["box"][2] - v["box"][0]))
            if b.get("method") == "option_grid" and v["kind"] == "p":
                v["size"] = min(v["size"], em * 0.88)
                v["leading"] = round(v["size"] * 1.24, 2)
            if b.get("method") == "exercise_row":
                v["size"] = min(v.get("size", em), em)
            if v["kind"] == "panel":
                keep_edges(v, start, w, em, scale)


def block_height(b, scale, ss):
    if b["kind"] == "panel":
        if b.get("method") in ("stacked_drawings", "staggered_drawings"):
            return max(
                sum(block_height(v, scale, ss) for v in cell)
                + ss
                * sum(
                    max(0, v["box"][1] - y)
                    for v, y in zip(
                        cell, [b["box"][1]] + [o["box"][3] for o in cell[:-1]]
                    )
                )
                for cell in b["rows"][0]
            )
        return sum(
            max(sum(block_height(v, scale, ss) for v in group) for group in row)
            for row in b["rows"]
        )
    h = b["box"][3] - b["box"][1]
    if b["kind"] == "figure":
        return h * min(1, scale + 0.025) + 1.7
    if b["kind"] == "table":
        if b.get("method") == "ruled_scan":
            return max(h, len(b["heights"]) * b["size"] * 1.19 * scale)
        return max(h * 0.96 * scale, len(b["heights"]) * b["size"] * 1.12 * scale)
    if b["kind"] == "p":
        math = [r for r in b["runs"] if r.get("expr")]
        if math:
            # Use observed ink height and the actual number of baselines.
            # A fraction needs separate numerator and denominator baselines.
            def depth(run):
                rows = run.get("system") or [run["expr"]]
                return sum(
                    2 if re.search(r"\[[^\[\]]+/[^\[\]]+\]", v) else 1 for v in rows
                )

            lines = max(map(depth, math))
            return max(h, b["size"] * max(1.14, lines)) * scale
        return max(b["size"] * scale * 1.08, b["leading"] * ss) * b.get("lines", 1)
    return h


def panel_pitch(panel, scale, ss):
    """Restore gaps between text beside a taller drawing, without growing the row."""
    if (
        panel.get("method")
        or not panel.get("placed")
        or len(panel["rows"]) != 1
        or ss <= 0
    ):
        return
    cells = panel["rows"][0]
    drawings = [c[0] for c in cells if len(c) == 1 and c[0]["kind"] == "figure"]
    if (
        len(drawings) != 1
        or len(cells) != 2
        or not all(cells)
        or drawings[0].get("choice")
    ):
        return
    text = next(c for c in cells if c[0] is not drawings[0])
    if len(text) < 2 or any(
        b["kind"] != "p"
        or b.get("before") is not None
        or b.get("tabs")
        or any(r.get("expr") or r.get("icon") for r in b["runs"])
        for b in text
    ):
        return
    image = drawings[0]
    left, top, right, bottom = union(text)
    x, y, u, v = image["box"]
    if (x < right and u > left) or min(bottom, v) - max(top, y) < (bottom - top) / 2:
        return
    heights = [block_height(b, scale, ss) for b in text]
    # Reserve one line of tolerance for wrapping and the cell's last mark.
    room = (
        block_height(image, scale, ss)
        - sum(heights)
        - median(b["size"] for b in text) * scale
    )
    if room <= 0:
        return
    gaps = []
    for a, b, h in zip(text, text[1:], heights):
        if b["box"][1] < a["box"][3]:
            return
        gaps.append(max(0, b["box"][1] - a["box"][1] - h))
    if sum(gaps) > 0:
        fraction = min(1, room / sum(gaps))
        for b, gap in zip(text[1:], gaps):
            b["before"] = round(gap * fraction / ss, 2)
        panel["restored_gaps"] = round(fraction * sum(gaps), 2)


def gaps(blocks, scale, ss, top, limit):
    """Reserve writing space between question groups from the actual line extents."""
    heights = [block_height(b, scale, ss) for b in blocks]
    slack = max(0, limit - top - sum(heights))
    used = 0
    before = []
    for b, h in zip(blocks, heights):
        target = b["box"][1] + min(1.0, (b["box"][3] - b["box"][1] - h) * 0.4)
        gap = max(0, target - top - used)
        before.append(gap)
        used += gap + h
    if sum(before) > slack:
        ratio = slack / sum(before)
        before = [t * ratio for t in before]
    return [round(n / ss, 2) for n in before]


def restore_pitch(pg, original, em):
    """Restore scan baselines after direct-output font compression.

    Word scales the spacing too. Track the old planned cursor and offset
    the accumulated compression only at real, non-overlapping row boundaries.
    Keep space for an ending mark, a footer and uncertain automatic wraps.
    """
    old_scale, old_ss = original
    scale, ss = pg["scale"]
    if not (0 < scale < old_scale and 0 < ss < old_ss and em > 0):
        return
    _, top, _, bottom = pg["margins"]
    for j, col in enumerate(pg["sections"][0]["columns"]):
        blocks = col["blocks"]
        if not blocks or any(
            b.get("method") == "vertical_fallback" or "before" in b for b in blocks
        ):
            continue
        keys = [f"0.{j}.{i}" for i in range(len(blocks))]
        before = [pg["spacing"][k] for k in keys]
        heights = [block_height(b, scale, ss) for b in blocks]
        # Reserve one normal line plus a square-root margin for accumulated
        # height uncertainty in panels, formulas and reflowable paragraphs.
        uncertain = sum(
            b["kind"] in {"panel", "table", "math"}
            or b.get("lines", 1) > 1
            or bool(b.get("tabs"))
            or any(r.get("expr") for r in b.get("runs", ()))
            for b in blocks
        )
        reserve = max(bottom, (3 if pg.get("footer") else 2) * em)
        reserve += em * (1 + uncertain**0.5)
        room = pg["height"] - reserve - top - sum(heights) - ss * sum(before)
        if room <= 0:
            continue
        debt = 0
        additions = []
        for i, (b, gap, height) in enumerate(zip(blocks, before, heights)):
            debt += (old_ss - ss) * gap
            # Tables, adjacent or overlapping objects and the first item
            # cannot reliably take a leading paragraph space.
            if (
                i
                and b["kind"] in {"p", "figure"}
                and b["box"][1] >= blocks[i - 1]["box"][3]
            ):
                additions.append(max(0, debt))
                debt = min(debt, 0)
            else:
                additions.append(0)
            debt += block_height(b, old_scale, old_ss) - height
        total = sum(additions)
        if total > 0:
            fraction = min(1, room / total)
            for key, delta in zip(keys, additions):
                if delta:
                    pg["spacing"][key] = round(
                        pg["spacing"][key] + delta * fraction / ss, 2
                    )
            pg.setdefault("pitch_restored", {})[str(j)] = round(total * fraction, 2)


def label_groups(blocks, lookup, em):
    """Keep short captions beside each drawing when they share the same line."""
    for i in range(len(blocks) - 2, -1, -1):
        panel, labels = blocks[i : i + 2]
        if (
            panel["kind"] != "panel"
            or labels["kind"] != "p"
            or panel.get("method")
            or len(panel["rows"]) != 1
        ):
            continue
        row = panel["rows"][0]
        if len(row) != len(labels["ids"]) or not all(
            len(c) == 1 and c[0]["kind"] == "figure" and not c[0].get("choice")
            for c in row
        ):
            continue
        spans = [lookup[s] for s in labels["ids"]]
        if not all(
            re.fullmatch(r"[一-鿿A-Za-z]{1,5}[:：]", s["text"])
            and -em < c[0]["box"][0] - s["box"][2] < em * 1.7
            and c[0]["box"][1] < s["y"] < c[0]["box"][3] + 0.4 * em
            for c, s in zip(row, spans)
        ):
            continue
        new = []
        for c, s in zip(row, spans):
            new.extend([[para([[s]], em * 6, s["box"][0], em)], c])
        panel.update(method="captioned_figures", rows=[new], box=union([panel, labels]))
        blocks.pop(i + 1)


def align_body(pg, col, page):
    """Target measured baselines while keeping each body paragraph reflowable."""
    import numpy as np

    from .inference import raster
    from .scan_math_regions import cluster, components, extent

    blocks = col["blocks"]
    origin, top = pg["margins"][:2]
    cursor = top
    pg["aligned"] = True
    pg["scale"] = [1.0, 1.0]
    for i, b in enumerate(blocks):
        x, y, u, v = b["box"]
        size = b["size"]
        pitch = b["leading"]
        lines = b["lines"]
        text = content(b)
        if b["role"] == "heading":
            if b.get("rule"):
                b["tracking"] = min(
                    b.get("tracking", 0),
                    max(0, (col["width"] - 5) / max(1, len(text)) - size),
                )
            elif text:
                b["size"] = round(min((u - x) / text_units(text), size * 1.12), 2)
        elif lines == 1 and len(b["runs"]) == 1 and page is not None and len(text) > 8:
            # Wide internal gutters in a single OCR span, for example multiple
            # fields on an address line. Preserve the exact observed characters.
            groups = cluster(components(page, b["box"], 3), 0, size * 0.72)
            if 2 <= len(groups) <= 5 and all(
                extent(g).width > size * 1.5 for g in groups
            ):
                idx = 0
                parts = []
                for g in groups[:-1]:
                    width = extent(g).width / size
                    if len(text) <= idx + 1:
                        break
                    end = min(
                        range(idx + 1, len(text)),
                        key=lambda j: abs(text_units(text[idx:j]) - width),
                    )
                    if abs(text_units(text[idx:end]) - width) > 0.39:
                        break
                    parts.append(text[idx:end])
                    idx = end
                if (
                    len(parts) == len(groups) - 1
                    and abs(text_units(text[idx:]) - extent(groups[-1]).width / size)
                    < 0.45
                ):
                    parts.append(text[idx:])
                    tabs = [round(extent(g).x0 - origin, 2) for g in groups[1:]]
                    if min(tabs) > 0:
                        b["tabs"] = tabs
                        b["runs"][0]["text"] = "\t".join(parts)
        start = (y + v - pitch * lines) * 0.5
        before = max(0, start - cursor)
        pg["spacing"][f"0.0.{i}"] = round(before, 2)
        cursor += pitch * lines + before + (5 if b.get("rule") else 0)
    if page is None or not any(b.get("rule") for b in blocks):
        return
    y = blocks[-1]["box"][3]
    end = min(y + 3 * blocks[-1]["size"], page.rect.height)
    if end - y > 3:
        rgb = raster(page, [0, y, page.rect.width, end], 2).astype(np.int16)
        rule = next(b["rule"] for b in blocks if b.get("rule"))
        rgb_rule = np.array(list(bytes.fromhex(rule)))
        mask = np.abs(rgb - rgb_rule).max(axis=2) < 48
        if mask.any(0).mean() > 0.57:
            blocks[-1]["rule"] = rule
            blocks[-1]["rule_gap"] = min(
                16, max(3, round(float(np.median(np.nonzero(mask)[0])) * 0.5) - 5)
            )


def include_labels(b, lookup, page):
    """Retain only owned label fragments outside the detector's image box."""
    source = fitz.Rect(b["box"])
    crop = fitz.Rect(source)
    regions = [list(source)]
    for sid in b.get("ids", []):
        if sid == (b.get("choice") or {}).get("id"):
            continue
        label = fitz.Rect(lookup[sid]["box"])
        if source.contains(label) or not source.intersects(label):
            continue
        extra = source | label
        if max(extra.width - source.width, extra.height - source.height) > 18:
            continue
        label = (label + (-0.65, -0.65, 0.65, 0.65)) & fitz.Rect(
            0, 0, page["width"], page["height"]
        )
        crop |= label
        regions.append(list(label))
    if max(
        crop.width - source.width, crop.height - source.height
    ) < 1.9 or crop.get_area() > min(
        source.get_area() * 1.55, 0.51 * page["width"] * page["height"]
    ):
        return
    b["clip_parts"] = regions
    b["box"] = [round(x, 3) for x in crop]
    if "width" in b:
        b["width"] *= crop.width / source.width


def align_scans(ir, pdf=None, *, measured=True):
    if not ir.get("specialist_calls") or ir.get("review"):
        return
    for pg in ir["pages"]:
        if (
            not pg.get("scan")
            or pg.get("aligned")
            or not pg["sections"]
            or pg.get("isolated_graphics")
        ):
            continue
        if len(pg["sections"]) > 1:
            # A shared page margin cannot be re-estimated by one section.
            # Retain planned column edges and refine only inline geometry.
            # The render-based vertical adjustment expects one continuous band.
            for section in pg["sections"]:
                left = pg["margins"][0]
                for col in section["columns"]:
                    runs = [
                        b
                        for b in col["blocks"]
                        if b["kind"] == "p" and b.get("size", 0) > 0
                    ]
                    if runs:
                        em = median(b["size"] for b in runs)
                        for b in runs:
                            line_style(b, left, col["width"], em, pg["scale"][0])
                    left += col["width"] + section["gap"]
            continue
        band = pg["sections"][0]
        if not all(c["blocks"] for c in band["columns"]):
            continue
        lookup = {s["id"]: s for s in pg["source"]}
        for c in band["columns"]:
            for v in c["blocks"]:
                if v.get("choice"):
                    v["choice"]["box"] = lookup[v["choice"]["id"]]["box"]
        column_geometry(pg, band)
        if any(
            b.get("method") == "flow_body" for c in band["columns"] for b in c["blocks"]
        ):
            if len(band["columns"]) == 1 and all(
                b["kind"] == "p" for b in band["columns"][0]["blocks"]
            ):
                align_body(
                    pg,
                    band["columns"][0],
                    pdf[pg["number"] - 1] if pdf is not None else None,
                )
            continue
        left, top, right, bottom = pg["margins"]
        em = median(
            [
                s["size"]
                for s in pg["source"]
                if s["source"] == "ocr"
                and not s.get("expr")
                and len(s["text"]) >= 5
                and s["size"] > 0
            ]
            or [s["size"] for s in pg["source"] if s.get("size", 0) > 0]
            or [10]
        )
        scale, ss = pg["scale"]
        pg["aligned"] = True
        for j, c in enumerate(band["columns"]):
            width = c["width"]
            origin = c["left"]
            inline_icons(
                pdf[pg["number"] - 1] if pdf is not None else None,
                c["blocks"],
                lookup,
                em,
                width,
            )
            from .scan_bands import arrange

            blocks = list(
                scan_neighbors(
                    arrange(
                        c["blocks"],
                        lookup,
                        pg.get("layout", []),
                        em,
                        pdf[pg["number"] - 1] if pdf is not None else None,
                    )
                )
            )
            label_groups(blocks, lookup, em)
            for i, v in enumerate(blocks):
                for item in leaves(v):
                    if item["kind"] == "figure" and not item.get("source_code"):
                        include_labels(item, lookup, pg)
                if (
                    v.get("method") == "fields"
                    and len(v["runs"]) == 3 * len(v["ids"]) - 1
                ):
                    tabs = [lookup[k]["box"][0] - origin for k in v["ids"][1:]]
                    if tabs and min(tabs) > 0 and tabs == sorted(tabs):
                        v["tabs"] = tabs
                        for r in v["runs"][2::3]:
                            r["text"] = "\t"
                blocks[i] = split_line(v, lookup, em, width)
                if v["kind"] == "panel" and not v.get("method"):
                    for cell in v["rows"][0]:
                        for ix, part in enumerate(cell):
                            if part["kind"] == "p" and not any(
                                r.get("expr") for r in part["runs"]
                            ):
                                cell[ix] = split_line(part, lookup, em, width)
            anchors = snap([b["box"][0] for b in blocks if b["kind"] == "p"], em * 0.38)
            for b in blocks:
                if b["kind"] == "panel":
                    keep_edges(b, origin, width, em, scale)
                else:
                    if b["kind"] == "p":
                        b["start_x"] = anchors[b["box"][0]]
                    line_style(b, origin, width, em, scale)
            paragraphs(blocks, origin, width, em, text_units)
            caption_rows(blocks, lookup, em)
            for block in blocks:
                if block["kind"] == "panel":
                    panel_pitch(block, scale, ss)
            c["blocks"] = blocks
            for block in blocks:
                if block.get("method") == "ruled_scan":
                    block["grid_left"] = max(0, block["box"][0] - origin)
            # Allow enough vertical slack for Word's ending paragraph and footer.
            reserved = max(bottom, (3 if pg.get("footer") else 2) * em)
            before = gaps(blocks, scale, ss, top, pg["height"] - reserved - em)
            for i, v in enumerate(before):
                pg["spacing"][f"0.{j}.{i}"] = v
        # With no local renderer, leave the same headroom as the first
        # pagination retry on dense scans. Preserve sparse answer sheets.
        if not measured and (
            len(band["columns"]) > 1
            or any(
                b["box"][3] > pg["height"] * 0.88
                for c in band["columns"]
                for b in c["blocks"]
            )
        ):
            pg["scale"] = [round(scale * 0.94, 4), round(ss * 0.94**1.5, 4)]
            restore_pitch(pg, (scale, ss), em)
        for col in band["columns"]:
            for block in col["blocks"]:
                if block.get("method") == "ruled_scan":
                    block["grid_scale"] = pg["scale"][0]

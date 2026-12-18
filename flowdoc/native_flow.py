"""Measured baselines, field rules and paragraphs in regular single-column PDF text."""

from statistics import median
from itertools import pairwise
import unicodedata
import pymupdf as fitz

from .parse import row_groups, union
from .plan import para
from .semantic import LABEL


def _rules(page):
    result = []
    for path in page.get_drawings():
        if (
            path["type"] != "s"
            or path.get("stroke_opacity", 1) < 0.5
            or len(path["items"]) != 1
        ):
            continue
        segment = path["items"][0]
        if segment[0] != "l":
            continue
        a, b = segment[1:3]
        if abs(a.y - b.y) > max(path["width"], 0.01) or a.x == b.x:
            continue
        result.append((min(a.x, b.x), max(a.x, b.x), a.y, path["width"]))
    return result


def _chars(page):
    raw = page.get_text(
        "rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP
    )
    return {
        (i, j): [c for part in line["spans"] for c in part["chars"]]
        for i, block in enumerate(raw["blocks"])
        for j, line in enumerate(block.get("lines", []))
    }


def _fields(row, block, lines, chars, right):
    """Use short baseline strokes as underline evidence, preserving live text."""
    em = block["size"]
    baseline = median(s["y"] for s in row)
    rules = [
        (a, b)
        for a, b, y, thickness in lines
        if 0 <= y - baseline <= 0.26 * em
        and thickness < 0.12 * em
        and b - a >= 0.45 * em
        and a >= row[0]["box"][0] - 0.2 * em
        and b <= right + em
        and a < row[-1]["box"][2] + em
    ]
    runs = []

    def put(text, style):
        if not text:
            return
        if (
            runs
            and "field_width" not in style
            and all(runs[-1].get(k) == v for k, v in style.items())
            and len(runs[-1]) == len(style) + 1
        ):
            runs[-1]["text"] += text
        else:
            runs.append(dict(text=text, **style))

    def gap(lo, hi):
        if hi - lo < 0.17 * em:
            return
        bounds = sorted({lo, hi} | {x for rule in rules for x in rule if lo < x < hi})
        for a, b in pairwise(bounds):
            if b - a < 0.17 * em:
                continue
            under = any(start <= (a + b) / 2 <= end for start, end in rules)
            put(
                "\u3000",
                dict(underline=under, field_width=round(b - a, 2), field_end=b),
            )

    last = None
    for s in row:
        if last is not None:
            gap(last, s["box"][0])
        text = s["text"].replace("\u00ad", "-")
        style = dict(
            bold=s.get("bold", False),
            italic=s.get("italic", False),
            color=s.get("color", 0),
        )
        glyphs = [
            c
            for c in chars.get(tuple(s["native_line"]), [])
            if s["box"][0] <= (c["bbox"][0] + c["bbox"][2]) / 2 <= s["box"][2]
        ]
        if not rules or "".join(c["c"] for c in glyphs).replace("\u00ad", "-") != text:
            put(text, style)
        else:
            for c, t in zip(glyphs, text):
                x = (c["bbox"][0] + c["bbox"][2]) / 2
                put(t, dict(style, underline=any(a <= x <= b for a, b in rules)))
        last = s["box"][2]
    if rules:
        gap(last, max(b for a, b in rules))
    return runs, len(rules)


def regular_flow(pg, page):
    """Require one text column and a dominant physical line pitch."""
    if (
        pg.get("scan")
        or pg.get("reviewed")
        or pg.get("native_flow")
        or len(pg.get("sections", [])) != 1
    ):
        return
    band = pg["sections"][0]
    if len(band["columns"]) != 1:
        return
    col = band["columns"][0]
    blocks = col["blocks"]
    if len(blocks) < 5 or any(
        b["kind"] != "p"
        or b.get("method")
        or not b.get("ids")
        or any(
            r.get("pos") or r.get("expr") or r.get("icon") for r in b.get("runs", [])
        )
        for b in blocks
    ):
        return
    source = {s["id"]: s for s in pg["source"]}
    items = [source[k] for b in blocks for k in b["ids"]]
    if any(
        s.get("source") != "pdf"
        or not s.get("native_line")
        or s.get("vertical")
        or s.get("recovered")
        or any(unicodedata.bidirectional(c) in {"R", "AL"} for c in s["text"])
        for s in items
    ):
        return
    rows = row_groups(items)
    if [s["id"] for row in rows for s in row] != [s["id"] for s in items]:
        return
    em = median(s["size"] for s in items)
    baselines = [median(s["y"] for s in row) for row in rows]
    distances = [b - a for a, b in pairwise(baselines)]
    if len(distances) < 5 or em <= 0:
        return
    pitch = median(distances)
    if not 1.2 * em <= pitch <= 3 * em or min(distances) < 0.95 * em:
        return
    if sum(abs(v - pitch) < pitch * 0.16 for v in distances) < 0.7 * len(distances):
        return
    if (
        sum(
            any(b["box"][0] - a["box"][2] > em * 4 for a, b in pairwise(row))
            for row in rows
        )
        > len(rows) / 3
    ):
        return
    left, top, right, bottom = pg["margins"]
    limit = pg["width"] - right
    width = col["width"]
    if (
        sum(union(row)[2] - union(row)[0] > 0.65 * width for row in rows)
        < len(rows) / 4
    ):
        return
    mapping = {k: b for b in blocks for k in b["ids"]}
    rules = _rules(page)
    chars = _chars(page) if rules else {}
    rebuilt = []
    for i, row in enumerate(rows):
        origin = mapping[row[0]["id"]]
        b = para([row], width, left, em)
        b.update(role=origin.get("role", "body"), bold=origin.get("bold", False))
        b["runs"], b["source_rules"] = _fields(row, b, rules, chars, limit)
        for run in b["runs"]:
            if "field_end" in run:
                end = run.pop("field_end")
                if run["field_width"] > em * 0.6:
                    run["field_stop"] = min(width - em / 8, end - left)
        x, y, u, v = b["box"]
        if b["align"] != "center":
            b["indent"] = max(0, x - left)
        text = "".join(r["text"] for r in b["runs"])
        previous = rebuilt[-1] if rebuilt else None
        if (
            previous
            and b["role"] == previous["role"] == "body"
            and b["align"] == previous["align"] == "left"
            and not (b["source_rules"] or previous["source_rules"])
            and abs(b["size"] - previous["size"]) < 0.08 * em
            and abs(distances[i - 1] - pitch) < pitch * 0.16
            and 0 <= limit - previous["row_end"] <= 1.65 * em
            and x - left < 0.6 * em
            and not LABEL.match(text)
            and b["size"] <= em * 1.12
        ):
            prev = previous["runs"][-1]["text"]
            if (
                prev
                and text
                and prev[-1].isascii()
                and text[0].isascii()
                and prev[-1].isalnum()
                and text[0].isalnum()
            ):
                b["runs"][0]["text"] = " " + b["runs"][0]["text"]
            previous["runs"].extend(b["runs"])
            previous["ids"].extend(b["ids"])
            previous["box"] = union([previous, b])
            previous["lines"] += 1
            previous["row_end"] = u
        else:
            b.update(row_end=u, baseline=baselines[i])
            rebuilt.append(b)
    # Target the measured baseline instead of adding the font's internal
    # leading to the gap between the ink boxes on every line.
    cursor = top
    spacing = {}
    for i, b in enumerate(rebuilt):
        h = pitch if b["lines"] > 1 else min(pitch, b["size"] * 1.32)
        start = b["baseline"] - h * 0.82
        if i == 0:
            top = max(1, start)
            cursor = top
        spacing[f"0.0.{i}"] = round(max(0, start - cursor), 2)
        b["leading"] = round(h, 2)
        cursor += spacing[f"0.0.{i}"] + h * b["lines"]
    if cursor + em / 3 >= pg["height"]:
        return
    bottom = min(bottom, max(1, pg["height"] - cursor - em / 2))
    pg.update(
        native_flow=True,
        spacing=spacing,
        margins=[left, top, right, bottom],
        scale=[0.94, 1.0],
    )
    col["blocks"] = rebuilt

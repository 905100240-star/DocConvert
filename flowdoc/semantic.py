"""Recover logical reading units while retaining their source line rectangles."""

import re
from statistics import median

from .parse import union

# Numeric, enclosed and single-letter list markers are script-independent.
# A bare digit or a decimal literal is not evidence of a new list item.
LABEL = re.compile(
    r"^(?:\d+[、.．)](?!\d)|[（(［\[]\s*(?:\d+|[^\W\d_]|[一二三四五六七八九十百]+)\s*[）)］\]]|[^\W\d_][、.．:：](?!\d)|[①-⑳]|[一二三四五六七八九十百]+[、.．])"
)
BOUNDARY = re.compile(r"^\S{1,8}[:：](?!\d)")


def content(b):
    return "".join(r["text"] for r in b.get("runs", [])).strip()


def eligible(b):
    return (
        b["kind"] == "p"
        and b.get("role") == "body"
        and b.get("lines") == 1
        and not b.get("method")
        and not b.get("tabs")
        and b.get("align") == "left"
        and not b.get("rule")
        and not b.get("bold")
        and "\t" not in content(b)
        and all(not r.get("expr") and not r.get("underline") for r in b.get("runs", []))
    )


def paragraphs(blocks, left, width, em, units):
    """Join question stems and confidently indented prose. Respect separate options."""
    for b in blocks:
        if b.get("placed") and b["kind"] == "panel" and not b.get("method"):
            start = left
            for cell, cell_width in zip(b["rows"][0], b["widths"]):
                if len(cell) > 1:
                    paragraphs(cell, start, cell_width, em, units)
                start += cell_width
    right = left + width
    edges = [
        b["box"][2]
        for b in blocks
        if eligible(b) and b["box"][2] - b["box"][0] > width * 0.64
    ]
    if (
        len(edges) >= 3
        and max(edges) < right - 2 * em
        and sum(e >= max(edges) - 0.85 * em for e in edges) >= 3
    ):
        right = max(edges)
    i = 0
    while i + 1 < len(blocks):
        a = blocks[i]
        i += 1
        t = content(a)
        if not eligible(a) or len(re.findall("[一-鿿]", t)) < 6 or width < em * 9:
            continue
        start = a["box"][0]
        numbered = LABEL.match(t)
        part = [a]
        for b in blocks[i : i + 7]:
            if not eligible(b):
                break
            text = content(b)
            if (
                not re.search("[一-鿿]", text)
                or LABEL.match(text)
                or BOUNDARY.match(text)
            ):
                break
            prev = part[-1]
            x, y, u, v = prev["box"]
            l, top, r, bottom = b["box"]
            pitch = top - y
            size = prev["size"]
            if not (
                0.78 * size <= b["size"] <= 1.32 * size
                and 1.02 * size <= pitch <= 2.25 * size
                and -0.35 * size < top - v < 1.07 * size
                and 0.6 * width <= u - x
                and u >= right - max(3.8 * size, 0.14 * width)
            ):
                break
            if len(part) > 1 and abs(l - part[1]["box"][0]) > 0.58 * em:
                break
            if numbered:
                if not -0.6 * em < l - start < 3.7 * em:
                    break
            elif not 0.9 * em < start - l < 3.3 * em or l > left + em * 1.9:
                break
            if re.search(r"[。？！?！:：；;]([”’）】])?$", content(prev)):
                break
            part.append(b)
        if len(part) == 1:
            continue
        boxes = [b["box"] for b in part]
        pitch = median([q[1] - p[1] for p, q in zip(boxes, boxes[1:])])
        size = median(b["size"] for b in part)
        # Match the width of full source lines. A right indent prevents an
        # over-wide Word column from pulling a long continuation up a line.
        edge = min(left + width, max(b[2] for b in boxes) + 0.42 * em)
        indent = max(0, median(b[0] for b in boxes[1:]) - left)
        target = median(
            (edge - b["box"][0]) / max(1, units(content(b))) for b in part[:-1]
        )
        runs = []
        for b in part:
            for r in b["runs"]:
                if runs and {k: v for k, v in r.items() if k != "text"} == {
                    k: v for k, v in runs[-1].items() if k != "text"
                }:
                    runs[-1]["text"] += r["text"]
                else:
                    runs.append(r.copy())
        blocks[i - 1 : i - 1 + len(part)] = [
            dict(
                a,
                kind="p",
                method="logical_paragraph",
                ids=[sid for b in part for sid in b["ids"]],
                box=union(part),
                runs=runs,
                lines=len(part),
                line_boxes=boxes,
                line_lengths=[len("".join(content(v).split())) for v in part],
                first_ids=part[0]["ids"],
                align="justify",
                offset=round(max(0, start - left), 2),
                continuation=round(indent, 2),
                right_space=round(max(0, left + width - edge), 2),
                size=round(min(1.11 * size, max(size, target)), 2),
                leading=round(min(2.13 * size, max(size * 1.2, pitch)), 2),
            )
        ]


def labels_after_figure(cell, lookup, em):
    """Detach complete bottom label rows from a diagram with parallel columns."""
    if len(cell) != 1:
        return
    pic = cell[0]
    if (
        pic["kind"] != "figure"
        or pic.get("choice")
        or not 4 <= len(pic["ids"]) <= 10
        or len(pic["ids"]) % 2
    ):
        return
    items = sorted([lookup[k] for k in pic["ids"]], key=lambda s: sum(s["box"][::2]))
    if any(
        s.get("expr")
        or s.get("vertical")
        or s.get("confidence", 0) < 0.85
        or len(s["text"]) > 9
        for s in items
    ):
        return
    cols = [
        sorted(items[j : j + 2], key=lambda s: s["box"][1])
        for j in range(0, len(items), 2)
    ]
    x, y, u, v = pic["box"]
    if any(
        abs(a["box"][0] - b["box"][0]) > em * 0.66
        or not 0.54 * em < b["box"][1] - a["box"][1] < 1.55 * em
        or not any(ch.isalpha() for ch in a["text"])
        or not re.search(r"\d", b["text"])
        for a, b in cols
    ):
        return
    starts = [min(s["box"][0] for s in col) for col in cols]
    tops = [col[0]["box"][1] for col in cols]
    if (
        min(tops) < y + 0.57 * (v - y)
        or max(tops) - min(tops) > 0.96 * em
        or min(tops) - y < em * 2.5
    ):
        return
    if starts[0] > x + em or max(s["box"][2] for s in cols[-1]) < u - em:
        return
    if any(
        max(v["box"][2] for v in c) > n - 0.22 * em for c, n in zip(cols, starts[1:])
    ):
        return
    if min(starts[i + 1] - starts[i] for i in range(len(cols) - 1)) < 2.6 * em:
        return
    # Clip only the recognized columns and keep the arrow tips between them.
    edges = (
        [x]
        + [
            (max(t["box"][2] for t in col) + n) * 0.5
            for col, n in zip(cols, starts[1:])
        ]
        + [u]
    )
    original = pic["clip_parts"][0] if pic.get("clip_parts") else pic["box"]
    parts = [
        [
            max(l, original[0]),
            max(y, original[1]),
            min(r, original[2]),
            min(original[3], t - 0.2),
        ]
        for l, r, t in zip(edges, edges[1:], tops)
        if l < original[2] and r > original[0]
    ]
    if len(parts) != len(cols):
        return
    rows = []
    for line in zip(*cols):
        runs = []
        for s in line:
            if runs:
                runs.append(dict(text="\t"))
            runs.append(dict(text=s["text"]))
        width = pic.get("width", u - x)
        size = min(
            0.92 * em,
            min(
                (end - a - 0.75) / len(s["text"])
                for a, end, s in zip(starts, starts[1:] + [u], line)
            ),
        )
        if size < 0.56 * em:
            return
        rows.append(
            dict(
                kind="p",
                role="body",
                lines=1,
                ids=[s["id"] for s in line],
                box=union(line),
                runs=runs,
                size=round(size, 2),
                leading=round(1.23 * size, 2),
                align="left",
                indent=0,
                bold=False,
                method="figure_labels",
                tabs=[round((a - x) * width / (u - x), 2) for a in starts[1:]],
            )
        )
    pic.update(box=[x, y, u, max(tops) - 0.2], clip_parts=parts, ids=[], alt="")
    cell.extend(rows)


def caption_rows(blocks, lookup, em):
    for b in blocks:
        if b.get("placed") and b["kind"] == "panel":
            for row in b["rows"]:
                for cell in row:
                    labels_after_figure(cell, lookup, em)

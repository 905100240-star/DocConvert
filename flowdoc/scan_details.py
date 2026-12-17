"""Small labelled graphics and multi-line answer options in scanned material."""

import re
import unicodedata
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import inside, overlap, rounded, row_groups, union
from .scan_math_regions import components, extent


def repair_ratio_bars(page, spans, protected, models, issues, em):
    """Require multiple regularly divided strips and matching text immediately to the left."""
    z = 4
    if page.rect.get_area() * z * z > 10_000_000:
        return []
    gray = cv2.cvtColor(raster(page, page.rect, z), cv2.COLOR_RGB2GRAY)
    mask = np.uint8(gray < 153)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    strips = []
    for x, y, w, h, area in stats:
        if not (
            3.5 * em * z < w < 12 * em * z
            and 0.32 * em * z < h < 0.86 * em * z
            and w > 7 * h
        ):
            continue
        patch = mask[y : y + h, x : x + w]
        heights = patch.sum(0)
        ticks = np.flatnonzero(heights > max(h * 0.65, np.median(heights) * 1.85))
        if not ticks.size:
            continue
        centers = [
            g.mean() for g in np.split(ticks, np.where(np.diff(ticks) > 2)[0] + 1)
        ]
        intervals = np.diff(centers)
        if (
            not 4 <= len(centers) <= 12
            or centers[0] > 0.07 * w
            or centers[-1] < w * 0.93
            or np.std(intervals) > 0.13 * np.mean(intervals)
        ):
            continue
        r = fitz.Rect(
            float(x / z) - 0.6,
            float(y / z) - 0.6,
            float((x + w) / z) + 0.6,
            float((y + h) / z) + 0.6,
        )
        if any(overlap(r, b) > 0.05 for b in protected):
            continue
        strips.append(r)
    result = []
    for r in strips:
        if not any(
            b != r and abs(b.y0 - r.y0) < em * 0.45 and abs(b.x0 - r.x0) < em * 20
            for b in strips
        ):
            continue
        cy = (r.y0 + r.y1) / 2
        left = [
            s
            for s in spans
            if r.x0 - em * 8 < s["box"][0] < r.x0
            and r.x0 - em < s["box"][2] < r.x1 + 0.5 * em
            and abs(sum(s["box"][1::2]) / 2 - cy) < em * 0.46
            and not s.get("expr")
            and s["source"] == "ocr"
        ]
        if len(left) != 1:
            continue
        s = left[0]
        if not re.fullmatch(r"[①-⑳一-鿿a-zA-Z：: ]+[\d_」\s]*", s["text"]):
            continue
        x, y, u, v = s["box"]
        clip = (
            fitz.Rect(
                x - 0.6, min(y, cy - 0.59 * em), r.x0 - 0.1, max(v, cy + 0.59 * em)
            )
            & page.rect
        )
        options = [models.recognize(raster(page, clip, k)) for k in (5, 8)]
        txt, q = options[0]
        if (
            txt != options[1][0]
            or min(q, options[1][1]) < 0.76
            or not re.fullmatch(r"[①-⑳一-鿿A-Za-z：: ]{1,10}[:：]", txt)
        ):
            continue
        if any(t is not s and overlap(t["box"], r) > 0.12 for t in spans):
            continue
        s.update(
            initial=[dict(s)],
            method="ratio_caption",
            text=txt,
            box=rounded(clip),
            confidence=q,
        )
        result.append(rounded(r))
        issues.append(dict(code="ratio_diagram", page=page.number + 1, box=rounded(r)))
    return result


def diagram_rows(page, layout, spans, figs, models, issues, em):
    """Refine an overlapping diagram proposal containing separate labelled steps.

    Keep low-resolution graphical annotations with a drawing only when the layout
    model proposed both the group and its detail. Never absorb a prose line.
    """
    for d in layout:
        if d["type"] != "image" or not 0.50 <= d["score"] < 0.58:
            continue
        r = fitz.Rect(d["box"])
        if not (3.8 * em < r.height < 9 * em and 8 * em < r.width < 29 * em):
            continue
        old = [b for b in figs if overlap(b, r) > 0.88]
        if not old or any(overlap(b, r) > 0.05 and b not in old for b in figs):
            continue
        hit = [s for s in spans if inside(s, r)]
        if not hit or any(
            s.get("expr")
            or s["source"] != "ocr"
            or re.search("[一-鿿]", s["text"])
            or len(s["text"]) > 12
            or overlap(s["box"], r) < 0.72
            for s in hit
        ):
            continue
        parts = components(page, r)
        anchors = [
            b
            for b in parts
            if b.x0 < r.x0 + em
            and 0.8 * em < b.width < 1.4 * em
            and 0.84 < b.height / b.width < 1.2
        ]
        if not 2 <= len(anchors) <= 4:
            continue
        anchors.sort(key=lambda t: t.y0)
        if any(b.y0 - a.y1 < em for a, b in zip(anchors, anchors[1:])):
            continue
        proposed = []
        for a in anchors:
            center = (a.y0 + a.y1) / 2
            labels = [s for s in hit if inside(s, a)]
            drawing = [
                b
                for b in parts
                if b.x0 > a.x1 + 0.45 * em
                and abs((b.y0 + b.y1) / 2 - center) < em * 1.44
            ]
            if (
                len(labels) != 1
                or not labels[0]["text"].isdigit()
                or not any(b.width > em * 1.3 and b.height > em * 1.3 for b in drawing)
            ):
                break
            readings = [
                models.recognize(raster(page, a + (-k, -k, k, k), 7))
                for k in (0.8, 1.2)
            ]
            if (
                readings[0][0] != readings[1][0]
                or min(t[1] for t in readings) < 0.9
                or unicodedata.normalize("NFKC", readings[0][0]) != labels[0]["text"]
                or not re.fullmatch("[①-⑳]", readings[0][0])
            ):
                break
            rect = extent(drawing) + (-0.7, -0.7, 0.7, 0.7)
            if any(inside(s, rect) and s not in hit for s in spans):
                break
            proposed.append((rounded(rect), labels[0], readings[0][0], a))
        if len(proposed) != len(anchors) or any(
            overlap(a[0], b[0]) > 0.01 for a, b in zip(proposed, proposed[1:])
        ):
            continue
        if any(
            not any(inside(s, rect) or s is lab for rect, lab, _, _ in proposed)
            for s in hit
        ):
            continue
        for b in old:
            figs.remove(b)
        for rect, s, txt, a in proposed:
            s.update(
                initial=[dict(s)],
                text=txt,
                box=rounded(a),
                method="diagram_step",
                size=em,
                y=a.y1,
            )
            figs.append(rect)
            issues.append(
                dict(code="diagram_annotation", page=page.number + 1, box=rect)
            )


def option_panels(page, spans, claimed, objects, issues, em, para):
    """Recover consecutive alphabetic labels and aligned continuation rows."""
    labels = re.compile(r"(?<![A-Za-z])([^\W\d_])[.．、]")
    for d in page:
        if d["type"] != "text" or d["score"] < 0.60:
            continue
        rows = row_groups(
            [
                s
                for s in spans
                if s["id"] not in claimed
                and inside(s, d["box"])
                and not s.get("vertical")
            ]
        )
        for idx, line in enumerate(rows[:-2]):
            head = []
            for s in line:
                cuts = [m.start() for m in labels.finditer(s["text"])]
                if not cuts or cuts[0] != 0:
                    break
                for i, start in enumerate(cuts):
                    end = cuts[i + 1] if i + 1 < len(cuts) else len(s["text"])
                    head.append((s, s["text"][start:end]))
            count = len(head)
            tokens = [unicodedata.normalize("NFKC", t[:2]) for _, t in head]
            if count < 2 or any(
                len(t) != 2 or not t[0].isalpha() or t[0].lower() == t[0].upper()
                for t in tokens
            ):
                continue
            if any(
                ord(b[0]) != ord(a[0]) + 1 or b[1] != a[1]
                for a, b in zip(tokens, tokens[1:])
            ):
                continue
            # At least two continuations are needed to corroborate the same
            # left anchors. Do not force a fixed number of lines per option.
            tail = []
            previous = line
            for row in rows[idx + 1 :]:
                dy = median(s["y"] for s in row) - median(s["y"] for s in previous)
                if (
                    len(row) != count
                    or not 0.65 * em < dy < 1.95 * em
                    or any(labels.search(s["text"]) for s in row)
                ):
                    break
                if tail and any(
                    abs(a["box"][0] - b["box"][0]) > em * 1.2
                    for a, b in zip(tail[0], row)
                ):
                    break
                tail.append(row)
                previous = row
            if len(tail) < 2:
                continue
            allitems = line + [s for row in tail for s in row]
            if {s["id"] for s, t in head} != {s["id"] for s in line} or any(
                s["id"] in claimed
                or s["source"] != "ocr"
                or s.get("expr")
                or s.get("parts")
                for s in allitems
            ):
                continue
            x = [s["box"][0] for s in tail[0]]
            if min(np.diff(x)) < em * 5 or any(
                not s["box"][0] - em < x[i] < s["box"][2]
                for i, (s, t) in enumerate(head)
            ):
                continue
            if any(
                b["box"][0] < a["box"][2] - em * 0.3
                for row in tail
                for a, b in zip(row, row[1:])
            ):
                continue
            box = union(allitems)
            if any(overlap(o["box"], box) > 0.05 for o in objects):
                continue
            cells = []
            for i, (s, txt) in enumerate(head):
                start = max(s["box"][0], x[i] - em * 1.4)
                end = min(s["box"][2], x[i + 1] - em if i + 1 < count else box[2])
                if end <= start:
                    break
                first = dict(s, box=[start, s["box"][1], end, s["box"][3]], text=txt)
                if txt != s["text"]:
                    first.update(
                        id=s["id"] + f".part{i}", initial=[s], method="option_split"
                    )
                blocks = [
                    para([[j]], box[2] - box[0], j["box"][0], em)
                    for j in [first] + [row[i] for row in tail]
                ]
                for block in blocks:
                    block.update(
                        align="left",
                        indent=0,
                        size=min(em, block["size"]),
                        leading=median(
                            b["y"] - a["y"]
                            for a, b in zip(
                                [row[i] for row in tail], [row[i] for row in tail[1:]]
                            )
                        ),
                    )
                cells.append((first, blocks))
            if len(cells) != count:
                continue
            for s in line:
                spans.remove(s)
            spans.extend(first for first, _ in cells)
            ids = [
                sid for _, blocks in cells for block in blocks for sid in block["ids"]
            ]
            claimed.update(ids)
            # Infer widths from source gutters, including the ragged last cell.
            edges = [box[0]] + x[1:] + [box[2]]
            widths = [b - a for a, b in zip(edges, edges[1:])]
            objects.append(
                dict(
                    kind="panel",
                    box=box,
                    rows=[[blocks for _, blocks in cells]],
                    widths=widths,
                    ids=ids,
                    method="option_grid",
                )
            )
            issues.append(
                dict(code="option_grid", box=box, page=int(ids[0].split(":")[0]))
            )
            break


def labelled_rows(col, queue, width, body, para):
    """Build a single outer row for a sequence of captions, pictures and equations."""
    for s in col[:]:
        if s not in col or s.get("method") not in (
            "ratio_caption",
            "diagram_step",
            "short_equation",
            "math_beside_figure",
            "inline_diagram_text",
        ):
            continue
        cy = sum(s["box"][1::2]) / 2
        labels = [v for v in col if abs(sum(v["box"][1::2]) / 2 - cy) < body * 0.57]
        figures = [
            v
            for v in queue
            if v["kind"] == "figure"
            and abs(sum(v["box"][1::2]) / 2 - cy) < body * 0.76
            and v["box"][3] - v["box"][1] < body * 3.8
        ]
        if not figures or len(labels) > 6:
            continue
        group = sorted(labels + figures, key=lambda v: v["box"][0])
        if any(
            a["box"][2] > b["box"][0] + body * 0.28 for a, b in zip(group, group[1:])
        ):
            continue
        if len(figures) > 1 and s.get("method") != "ratio_caption":
            continue
        if any(not v.get("expr") and len(v["text"]) > 17 for v in labels):
            continue
        box = union(group)
        if box[2] - box[0] > width * 1.09:
            continue
        cells = []
        widths = []
        for b in group:
            x, y, u, v = b["box"]
            length = u - x
            if "kind" in b:
                cells.append([b])
                widths.append(length + 2)
                queue.remove(b)
            else:
                p = para([[b]], width, x, body)
                p.update(align="left", indent=0, role="body", bold=False)
                cells.append([p])
                widths.append(
                    max(length + 6, body * 1.6, len(b["text"]) * body * 0.73 + 3)
                )
                col.remove(b)
        queue.append(
            dict(
                kind="panel",
                widths=widths,
                box=box,
                rows=[cells],
                ids=[sid for cell in cells for b in cell for sid in b["ids"]],
                method="labelled_row",
            )
        )

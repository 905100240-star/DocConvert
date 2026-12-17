"""Measure scan paragraph positions against locally rendered DOCX characters."""

import unicodedata
from collections import defaultdict
from statistics import median

import pymupdf as fitz


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if not c.isspace())


def glyphs(page):
    stream = []
    points = []
    data = page.get_text("rawdict", flags=0)
    for block in data["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                for ch in span["chars"]:
                    text = norm(ch["c"])
                    if not text:
                        continue
                    x, y, u, v = ch["bbox"]
                    points.extend([(x, (y + v) / 2)] * len(text))
                    stream.append(text)
    return "".join(stream), points


def anchors(page, rendered):
    """Use only unambiguous prefixes of original OCR spans with known geometry."""
    text, points = glyphs(rendered)
    out = {}
    for s in page["source"]:
        if s.get("vertical") or s.get("expr") or s["source"] != "ocr":
            continue
        a, b, u, v = s["box"]
        if u - a < 10 or v - b < 3:
            continue
        t = norm(s["text"])
        for n in (10, 7, 5, 4):
            if n > len(t):
                continue
            key = t[:n]
            idx = text.find(key)
            if idx < 0 or text.find(key, idx + 1) >= 0:
                continue
            x, y = points[idx]
            out[s["id"]] = (round(x - a, 2), round(y - (b + v) / 2, 2))
            break
    return out


def leaves(b):
    if b["kind"] == "panel":
        for row in b["rows"]:
            for cell in row:
                for v in cell:
                    yield from leaves(v)
    else:
        yield b


def image_offsets(page, rendered):
    """Match only unique dimensions of the actual 3x image crops on this page."""
    src = defaultdict(list)
    dest = defaultdict(list)
    for band in page["sections"]:
        for c in band["columns"]:
            for b in c["blocks"]:
                for pic in leaves(b):
                    if pic["kind"] != "figure":
                        continue
                    r = fitz.Rect(pic["box"]) & fitz.Rect(
                        0, 0, page["width"], page["height"]
                    )
                    dims = (r * fitz.Matrix(3, 3)).irect
                    src[dims.width, dims.height].append(r)
    for item in rendered.get_image_info():
        dest[item["width"], item["height"]].append(fitz.Rect(item["bbox"]))
    result = {}
    for key in src.keys() & dest.keys():
        if len(src[key]) == len(dest[key]) == 1:
            a = src[key][0]
            b = dest[key][0]
            result[tuple(round(v, 2) for v in a)] = (
                round((b.x0 + b.x1 - a.x0 - a.x1) / 2, 2),
                round((b.y0 + b.y1 - a.y0 - a.y1) / 2, 2),
            )
    return result


def remaining_space(ir, pdf):
    """Leave room for Word paragraph marks, the footer, and any trailing figures."""
    out = {}
    for k, (p, rendered) in enumerate(zip(ir["pages"], pdf)):
        if not p.get("aligned"):
            continue
        height = p["height"]
        bottom = p["margins"][3]
        limit = height - max(24, bottom) - 8
        boxes = [
            s["bbox"]
            for b in rendered.get_text("dict", flags=0)["blocks"]
            for line in b.get("lines", [])
            for s in line["spans"]
            if not (
                s["bbox"][1] > height - max(26, bottom * 0.48 + 14)
                and s.get("color") == 0x665D56
            )
            and s["text"].strip()
        ]
        boxes.extend(v["bbox"] for v in rendered.get_image_info())
        for j, col in enumerate(p["sections"][0]["columns"]):
            ends = [
                v
                for x, y, u, v in boxes
                if col["left"] - 3 < (x + u) * 0.5 < col["left"] + col["width"] + 3
            ]
            out[k, j] = max(0, limit - max(ends, default=limit))
    return out


def scan_errors(ir, pdf):
    results = {}
    if len(pdf) != len(ir["pages"]):
        return results
    for page, rendered in zip(ir["pages"], pdf):
        if not page.get("aligned"):
            continue
        found = anchors(page, rendered)
        images = image_offsets(page, rendered)
        for j, c in enumerate(page["sections"][0]["columns"]):
            for i, b in enumerate(c["blocks"]):
                matches = [
                    found[s]
                    for v in leaves(b)
                    if v["kind"] == "p"
                    for s in v.get("first_ids", v["ids"])
                    if s in found
                ]
                if not matches and b["box"][1] < page["height"] * 0.92:
                    matches = [
                        images[key]
                        for v in leaves(b)
                        if v["kind"] == "figure"
                        and (key := tuple(round(n, 2) for n in v["box"])) in images
                    ]
                if matches:
                    results[(page["number"] - 1, j, i)] = tuple(
                        median(g) for g in zip(*matches)
                    )
    return results


def refine_spacing(ir, errors, clearance):
    """Distribute vertical corrections over inter-block space, never move glyphs."""
    changes = {}
    for k, page in enumerate(ir["pages"]):
        if not page.get("aligned"):
            continue
        ss = page["scale"][1]
        for j, col in enumerate(page["sections"][0]["columns"]):
            blocks = col["blocks"]
            anchors = [
                (i, errors[k, j, i][1])
                for i in range(len(blocks))
                if (k, j, i) in errors
                and abs(errors[k, j, i][0]) < max(28, 0.18 * col["width"])
            ]
            if len(anchors) < 3:
                continue
            if max(abs(v) for i, v in anchors) < 4:
                continue
            previous = -1
            applied = 0
            for idx, err in anchors:
                if abs(err) > page["height"] * 0.35:
                    continue
                shift = -err - applied
                # Retain clearance near the bottom of the text area.
                room = (
                    page["height"]
                    - max(page["margins"][3], 24)
                    - blocks[idx]["box"][3]
                    - err
                    - applied
                    - 6
                )
                shift = min(shift, max(0, room), max(0, clearance[k, j] - applied))
                if abs(shift) < 1.2:
                    continue
                first = max(previous + 1, 0)
                slots = [i for i in range(first, idx + 1) if i > 0 or j > 0]
                if not slots:
                    continue
                names = [f"0.{j}.{i}" for i in slots]
                old = [page["spacing"][n] * ss for n in names]
                if shift < 0:
                    if sum(old) < 0.1:
                        continue
                    factor = max(0, 1 + shift / sum(old))
                    new = [t * factor for t in old]
                else:
                    weights = [
                        max(1.5, blocks[i]["box"][1] - blocks[i - 1]["box"][3])
                        if i
                        else 2
                        for i in slots
                    ]
                    new = [t + shift * w / sum(weights) for t, w in zip(old, weights)]
                applied += sum(new) - sum(old)
                for name, val in zip(names, new):
                    changes[(k, name)] = round(max(0, val) / ss, 2)
                previous = idx
    return changes

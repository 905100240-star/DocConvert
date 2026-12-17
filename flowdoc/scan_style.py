"""Recover single-column body flow, form lines and large colour headings from scans."""

import re
import unicodedata
from statistics import median

import cv2
import numpy as np

from .inference import raster
from .parse import inside, union
from .scan_math_regions import components


def cells(text):
    return sum(
        1 if unicodedata.east_asian_width(t) in ("W", "F", "A") else 0.51 for t in text
    )


def bind_body(blocks, lookup, layout, width):
    """Require a dense run of similarly spaced full-width CJK lines."""
    areas = []
    for d in layout:
        if d["type"] != "text" or d["score"] < 0.68:
            continue
        rows = [b for b in blocks if inside(b, d["box"])]
        if len(rows) < 2 or any(
            b["kind"] != "p" or any(r.get("expr") for r in b["runs"]) for b in rows
        ):
            continue
        seq = [lookup[k] for b in rows for k in b["ids"]]
        if len(seq) < 3 or seq[0]["box"][2] - seq[0]["box"][0] < 0.47 * width:
            continue
        if any(
            v["source"] != "ocr" or len(re.findall("[一-鿿]", v["text"])) < 5
            for v in seq
        ):
            continue
        dys = np.diff([sum(v["box"][1::2]) * 0.5 for v in seq])
        if min(dys) < 9 or max(dys) > min(dys) * 1.33:
            continue
        pitch = median(dys.tolist())
        size = median(
            (v["box"][2] - v["box"][0]) / max(cells(v["text"]), 1) for v in seq
        )
        if not 0.40 * pitch < size < 0.94 * pitch or not 7 < size < 26:
            continue
        if any(
            abs(v["box"][0] - seq[1]["box"][0]) > size * 0.85 for v in seq[1:]
        ) or any(abs(v["box"][2] - seq[0]["box"][2]) > size * 1.6 for v in seq[:-1]):
            continue
        if any(b in old for _, _, old, _ in areas for b in rows):
            continue
        areas.append((pitch, size, rows, seq))
    if not areas or sum(len(seq) for _, _, _, seq in areas) < 8:
        return
    size = median(a[1] for a in areas)
    pitch = median(a[0] for a in areas)
    if any(
        abs(t - pitch) > 0.17 * pitch or abs(s - size) > size * 0.18
        for t, s, _, _ in areas
    ):
        return
    left = median(v["box"][0] for _, _, _, seq in areas for v in seq[1:])
    right = median(v["box"][2] for _, _, _, seq in areas for v in seq[:-1])
    if right - left < width * 0.53:
        return
    size = round(size * 2) / 2
    for _, _, rows, seq in areas:
        if blocks.index(rows[-1]) - blocks.index(rows[0]) + 1 != len(rows):
            continue
        text = "".join(s["text"] for s in seq)
        header = re.match(r"^[一二三四五六七八九十]+[、.．][^，。！？]{2,22}。", text)
        runs = [dict(text=text)]
        if header:
            runs = [dict(text=header[0], bold=True), dict(text=text[header.end() :])]
        first = rows[0]
        first.update(
            role="body",
            lines=len(seq),
            indent=round(max(0, seq[0]["box"][0] - left), 1),
            align="justify",
            runs=runs,
            bold=False,
            leading=pitch,
            size=size,
            ids=[s["id"] for s in seq],
            box=union(seq),
            method="flow_body",
        )
        for b in rows[1:]:
            blocks.remove(b)
    for b in blocks:
        if b["kind"] != "p" or b.get("method") == "flow_body":
            continue
        r = b["box"]
        if b["role"] == "heading" and r[1] < width * 0.42:
            b.update(align="center", indent=0, leading=b["size"] * 1.5)
        else:
            b.update(
                size=size,
                leading=pitch,
                align="left",
                role="body",
                bold=False,
                indent=max(0, r[0] - left),
            )
    return left - 2, width - right - 2


def tint(page, b):
    if len(b["runs"]) != 1:
        return
    s = b["runs"][0]
    text = s["text"]
    if s.get("expr") or not 5 <= len(text) <= 55 or cells(text) < len(text) * 0.85:
        return
    r = b["box"]
    im = raster(page, r, 3)
    if min(im.shape[:2]) < 10:
        return
    red, green, blue = im.astype(np.int16).transpose(2, 0, 1)
    redink = (red > 130) & (red - green > 65) & (red - blue > 55)
    yellow = (red > 200) & (green > 190) & (blue < 110)
    cyan = (green > 185) & (blue > 175) & (red < 80)
    # Subpixel fringes on black strokes can be pure red for a pixel or two.
    solid = cv2.erode(redink.astype("uint8"), np.ones((3, 3), "uint8"))
    if max(solid.mean(), yellow.mean(), cyan.mean()) < 0.025:
        return
    values = []
    n = cells(text)
    cur = 0
    for c in text:
        end = cur + cells(c)
        a, u = round(cur / n * im.shape[1]), round(end / n * im.shape[1])
        cur = end
        if u <= a:
            return
        col = 0xD50C24 if solid[:, a:u].mean() > 0.028 else 0
        bg = (
            "FFFF00"
            if yellow[:, a:u].mean() > 0.45
            else "00FFFF"
            if cyan[:, a:u].mean() > 0.45
            else None
        )
        if values and values[-1]["color"] == col and values[-1]["shade"] == bg:
            values[-1]["text"] += c
        else:
            values.append(dict(s, text=c, color=col, shade=bg))
    if len(values) > 8:
        return
    b["runs"] = values
    b["align"] = "center"
    b["indent"] = 0
    if b["role"] == "heading":
        b.update(size=min(b["size"] * 1.10, (r[2] - r[0]) / n), leading=b["size"] * 1.6)
        if redink.mean() > 0.05 and r[1] < 0.18 * page.rect.height:
            clip = [
                0,
                r[3],
                page.rect.width,
                min(r[3] + b["size"] * 0.76, page.rect.height),
            ]
            red, green, blue = raster(page, clip, 2).astype(np.int16).transpose(2, 0, 1)
            if ((red - green > 70) & (red - blue > 50)).any(0).mean() > 0.48:
                b["rule"] = "CE1234"
                b["tracking"] = max(0, min(6, (r[2] - r[0]) / n - b["size"]))


def form_lines(page, b, lookup):
    if not 2 <= len(b["ids"]) <= 6:
        return
    spans = [lookup[s] for s in b["ids"]]
    if not all(re.fullmatch(r"[一-鿿]{1,6}[：:]", s["text"]) for s in spans):
        return
    r = b["box"]
    parts = components(page, [r[0], r[1], page.rect.width, r[3] + 4], 3)
    runs = []
    for s in spans:
        x, y, u, v = s["box"]
        lines = [
            a
            for a in parts
            if u - 1 < a.x0 < u + b["size"] * 1.35
            and a.width > 2.3 * b["size"]
            and a.height < 1.8
            and abs(a.y1 - v) < b["size"] * 0.45
        ]
        if len(lines) != 1:
            return
        if runs:
            runs.append(dict(text="　"))
        runs.extend(
            [
                dict(text=s["text"]),
                dict(
                    text="　" * max(2, round(lines[0].width / b["size"])),
                    underline=True,
                ),
            ]
        )
    b.update(runs=runs, align="center", indent=0, method="fields")


def style_scan(page, sections, spans, layout, issues):
    if len(sections) != 1 or len(sections[0]["columns"]) != 1:
        return
    col = sections[0]["columns"][0]
    blocks = col["blocks"]
    lookup = {s["id"]: s for s in spans}
    margin = None
    if blocks and all(
        b["kind"] == "p" and not any(r.get("expr") for r in b["runs"]) for b in blocks
    ):
        margin = bind_body(blocks, lookup, layout, page.rect.width)
        if margin:
            col["width"] = page.rect.width - sum(margin)
            issues.append(dict(code="paragraph_reflow", page=page.number + 1))
    for b in blocks:
        if (
            b["kind"] == "p"
            and b["box"][1] < 0.22 * page.rect.height
            and b.get("lines") == 1
        ):
            tint(page, b)
            form_lines(page, b, lookup)
    return margin

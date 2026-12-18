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
        if min(dys) <= 0 or max(dys) > min(dys) * 1.33:
            continue
        pitch = median(dys.tolist())
        size = median(
            (v["box"][2] - v["box"][0]) / max(cells(v["text"]), 1) for v in seq
        )
        if not 0.40 * pitch < size < 0.94 * pitch:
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
        runs = [dict(text=text)]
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
        if b["role"] == "heading":
            centered = abs((r[0] - left) - (right - r[2])) <= size
            b.update(
                align="center" if centered else "left",
                indent=0 if centered else max(0, r[0] - left),
                leading=b["size"] * 1.5,
            )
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


def reverse_colors(rgb):
    """Look for bright strokes across a continuous darker, saturated field."""
    if min(rgb.shape[:2]) < 4:
        return
    pixels = rgb.astype(np.int16)
    # Antialiasing in a low-resolution scan mixes glyphs into the field.
    # Test consistency of the chromatic direction before estimating its tone.
    chroma = np.ptp(pixels, axis=2)
    colored = chroma >= 255 / 4
    if colored.mean() < 0.5:
        return
    hues = pixels[colored]
    chromatic = (hues - hues.min(axis=1, keepdims=True)) / chroma[colored, None]
    if (
        np.abs(chromatic - np.median(chromatic, axis=0)).max(axis=1) > 0.2
    ).mean() > 0.1:
        # Solid fills may have a distinct outline colour. Require a
        # majority of pixels to support the same fill in this case.
        field = np.median(pixels.reshape(-1, 3), axis=0)
        if (np.abs(pixels - field).max(axis=2) < np.ptp(field) / 4).mean() < 0.5:
            return
        hues = hues[np.abs(hues - field).max(axis=1) < np.ptp(field) / 4]
        if not len(hues):
            return
    saturation = np.ptp(hues, axis=1)
    bg = np.median(hues[saturation >= np.median(saturation)], axis=0)
    bright = (pixels.min(axis=2) > 255 * 0.85) & (
        pixels.mean(axis=2) > bg.mean() + 255 / 5
    )
    if not 0.035 < bright.mean() < 0.45:
        return
    for band in np.array_split(bright, 4, axis=1):
        if band.mean() < 0.01:
            return
    ink = np.median(pixels[bright], axis=0)
    return "".join(f"{int(c):02X}" for c in bg), int(ink[0]) * 65536 + int(
        ink[1]
    ) * 256 + int(ink[2])


def tint(page, b, *, reverse_only=False):
    """Transfer only a consistent foreground or background hue. Ignore fringes."""
    if len(b["runs"]) != 1:
        return
    run = b["runs"][0]
    if run.get("expr") or not run.get("text", "").strip():
        return
    r = b["box"]
    if page is not None and (
        r[2] <= r[0] or r[3] <= r[1] or (r[2] - r[0]) * (r[3] - r[1]) * 9 > 4_000_000
    ):
        return
    im = raster(page, r, 3)
    if min(im.shape[:2]) < 3:
        return
    # Sample colour statistics with a bounded area, independently of DPI.
    stride = max(1, int(np.ceil((im.shape[0] * im.shape[1] / 65536) ** 0.5)))
    reverse = reverse_colors(im[::stride, ::stride])
    if reverse and not run.get("color"):
        run["shade"], run["color"] = reverse
        b["reverse_text"] = True
        return
    if reverse_only:
        return
    # Saturation excludes neutral paper, pale shadows and black strokes.
    # Erode single-pixel colour fringes introduced by antialiasing.
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] > 255 * 0.4) & (hsv[:, :, 2] > 255 * 0.22)).astype(np.uint8)
    solid = cv2.erode(mask, np.ones((3, 3), np.uint8))
    if solid.mean() < 0.02:
        return
    # Background tints require broad coverage. For ink, reject mixed hues
    # and partial highlights rather than colouring an arbitrary text range.
    pixels = im[solid.astype(bool)]
    colour = np.median(pixels, axis=0).astype(int)
    if (np.abs(pixels - colour).max(axis=1) < 40).mean() < 0.75:
        return
    occupied = solid.any(axis=0)
    if not all(part.any() for part in np.array_split(occupied, 4)):
        return
    value = int(colour[0] * 65536 + colour[1] * 256 + colour[2])
    if solid.mean() > 0.5:
        run["shade"] = f"{value:06X}"
    elif solid.mean() < 0.35 and not run.get("color"):
        run["color"] = value
    else:
        return
    if b["role"] == "heading" and not run.get("shade") and page is not None:
        floor = min(r[3] + b["size"], page.rect.height)
        if floor <= r[3]:
            return
        clip = [0, r[3], page.rect.width, floor]
        strip = raster(page, clip, 2).astype(np.int16)
        similar = np.abs(strip - colour).max(axis=2) < 48
        if similar.mean(axis=1).max() > 0.5:
            b["rule"] = f"{value:06X}"


def form_lines(page, b, lookup):
    if not 2 <= len(b["ids"]) <= 6:
        return
    spans = [lookup[s] for s in b["ids"]]
    if not all(re.fullmatch(r"[^\W\d_]+[：:]", s["text"]) for s in spans):
        return
    r = b["box"]
    parts = components(page, [r[0], r[1], page.rect.width, r[3] + b["size"] * 0.4], 3)
    runs = []
    for s in spans:
        x, y, u, v = s["box"]
        lines = [
            a
            for a in parts
            if u - b["size"] * 0.1 < a.x0 < u + b["size"] * 1.35
            and a.width > 2.3 * b["size"]
            and a.height < b["size"] * 0.18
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
        b["kind"] == "p"
        and not b.get("method")
        and not any(r.get("expr") for r in b["runs"])
        for b in blocks
    ):
        margin = bind_body(blocks, lookup, layout, page.rect.width)
        if margin:
            col["width"] = page.rect.width - sum(margin)
            issues.append(dict(code="paragraph_reflow", page=page.number + 1))
    for b in blocks:
        if (
            b["kind"] == "p"
            and b.get("method") != "vertical_fallback"
            and b.get("lines") == 1
        ):
            if (
                b.get("role") == "heading"
                or b.get("size", 0) > 0
                and b["box"][2] - b["box"][0] >= 0.4 * page.rect.width
            ):
                tint(page, b)
            elif any(
                d["type"] in ("text", "paragraph_title", "doc_title")
                and d["score"] >= 0.6
                and inside(b, d["box"])
                for d in layout
            ):
                tint(page, b, reverse_only=True)
            form_lines(page, b, lookup)
    return margin

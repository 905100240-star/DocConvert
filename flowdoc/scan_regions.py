"""Recover rotated margin text and bind standalone labels to diagram choices."""

import re
from collections import Counter
from difflib import SequenceMatcher
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import inside, overlap, rounded


def margin_pass(page, layout, spans, models, issues):
    """Re-read slender side notes in both directions. Never rotate page body text."""
    for i, d in enumerate(layout):
        if d["type"] != "aside_text" or d["score"] < 0.58:
            continue
        r = fitz.Rect(d["box"])
        if r.height < 1.85 * r.width or r.width < 3:
            continue
        if r.x1 > page.rect.width * 0.17 and r.x0 < page.rect.width * 0.83:
            continue
        hit = [s for s in spans if inside(s, r)]
        if not hit or any(
            s.get("expr") or s["source"] != "ocr" or overlap(s["box"], r) < 0.54
            for s in hit
        ):
            continue
        if any(
            z["type"] in ("table", "chart", "image") and overlap(r, z["box"]) > 0.3
            for z in layout
        ):
            continue
        if len(hit) == 1 and hit[0]["confidence"] > 0.95:
            hit[0]["vertical"] = True
            continue
        img = raster(page, r, 5)
        opts = []
        for rotation in (1, 3):
            rgb = np.rot90(img, rotation)
            text, conf = models.recognize(rgb)
            if conf < 0.55:
                continue
            opts.append((text, conf, rotation))
            if conf > 0.97:
                continue
            # Faint coloured printing may have a better contrast in one colour channel.
            for channel in (1, 2):
                contrast = np.clip(2.0 * rgb[:, :, channel] - 253, 0, 255).astype(
                    np.uint8
                )
                text, q = models.recognize(cv2.cvtColor(contrast, cv2.COLOR_GRAY2RGB))
                opts.append((text, q, rotation))
        if not opts:
            continue
        counts = Counter(v for v, q, _ in opts if q > 0.84)
        text, q, rotation = max(opts, key=lambda x: (counts[x[0]], x[1]))
        if (
            q < 0.94
            or (q < 0.97 and counts[text] < 2)
            or not re.search("[一-鿿]", text)
            or "#" in text
        ):
            continue
        old = "".join(
            s["text"]
            for s in sorted(hit, key=lambda v: v["box"][1], reverse=rotation == 3)
        )
        if len(text) < len(old) * 0.82 or len(text) > len(old) * 2.4:
            continue
        if any(
            v not in text
            for s in hit
            if s["confidence"] > 0.75
            for v in re.findall(r"\d+(?:\.\d+)?", s["text"])
        ):
            continue
        if SequenceMatcher(None, old, text, autojunk=False).ratio() < 0.44:
            continue
        for s in hit:
            spans.remove(s)
        spans.append(
            dict(
                id=f"{page.number + 1}:margin.{i}",
                source="ocr",
                method="margin",
                text=text,
                box=d["box"],
                vertical=True,
                confidence=q,
                size=round(r.width * 0.85, 2),
                y=r.y1,
                initial=hit,
                rotation=90 * rotation,
            )
        )
        if old != text:
            issues.append(
                dict(code="margin_reread", page=page.number + 1, box=d["box"])
            )


LABEL = re.compile(r"[\[（(【]?\s*([A-Ha-h])\s*[.．、)）\]】]?")


def letter(text):
    match = LABEL.fullmatch(text.strip())
    return match[1].upper() if match else ""


def near_left(s, r, em):
    x, y, u, v = s["box"]
    return (
        r.y0 - 1 < (y + v) / 2 < r.y1 + 2
        and r.x0 - em * 2.6 < x < r.x0
        and r.x0 - em < u < r.x0 + em * 0.35
        and v - y < em * 1.75
    )


def read_label(page, models, x, cy, h):
    candidates = []
    for width in (1.5, 1.75, 2):
        box = fitz.Rect(x - width * h, cy - h * 0.65, x, cy + h * 0.65) & page.rect
        if box.is_empty:
            continue
        txt, q = models.recognize(raster(page, box, 8))
        if letter(txt) and q > 0.82:
            candidates.append((txt, q, rounded(box)))
    if not candidates:
        return
    counts = Counter(letter(v) for v, _, _ in candidates)
    key, votes = counts.most_common(1)[0]
    if votes < 2:
        return
    return max((c for c in candidates if letter(c[0]) == key), key=lambda t: t[1])


def bind_choices(page, spans, objects, claimed, models, issues):
    """Require geometry and actual printed letters. Do not manufacture an A–D sequence."""
    em = median([s["size"] for s in spans if s["size"] > 5] or [9])
    rows = []
    for fig in sorted(
        (f for f in objects if f["kind"] == "figure"), key=lambda f: f["box"][1]
    ):
        r = fitz.Rect(fig["box"])
        for row in rows:
            top = max(o["box"][1] for o in row)
            bottom = min(o["box"][3] for o in row)
            if min(bottom, r.y1) - max(top, r.y0) > 0.55 * min(bottom - top, r.height):
                row.append(fig)
                break
        else:
            rows.append([fig])
    for row in rows:
        if not 2 <= len(row) <= 8:
            continue
        row.sort(key=lambda o: o["box"][0])
        boxes = [fitz.Rect(f["box"]) for f in row]
        if any(a.x1 >= b.x0 for a, b in zip(boxes, boxes[1:])):
            continue
        nearby = [
            [
                s
                for s in spans
                if s["id"] not in claimed
                and s["source"] == "ocr"
                and not s.get("expr")
                and near_left(s, r, em)
            ]
            for r in boxes
        ]
        known = [
            (i, g[0])
            for i, g in enumerate(nearby)
            if len(g) == 1 and letter(g[0]["text"])
        ]
        if len(known) < 2:
            continue
        origins = {ord(letter(s["text"])) - i for i, s in known}
        if len(origins) != 1:
            continue
        base = origins.pop()
        y = median((s["box"][1] + s["box"][3]) / 2 for i, s in known)
        height = median(s["box"][3] - s["box"][1] for _, s in known)
        if any(abs(y - (s["box"][1] + s["box"][3]) / 2) > em * 0.7 for _, s in known):
            continue
        for i, (obj, r, items) in enumerate(zip(row, boxes, nearby)):
            if len(items) > 1 or not r.y0 - 1 <= y <= r.y1 + 2:
                continue
            if items and letter(items[0]["text"]):
                s = items[0]
            else:
                if items:
                    continue
                result = read_label(page, models, r.x0, y, height)
                if not result:
                    continue
                val, q, box = result
                if ord(letter(val)) != base + i or any(
                    overlap(box, b["box"]) > 0.2 for b in objects
                ):
                    continue
                if any(overlap(b["box"], box) > 0.14 for b in spans):
                    continue
                s = dict(
                    id=f"{page.number + 1}:option.{len(spans)}",
                    source="ocr",
                    method="option",
                    text=val,
                    box=box,
                    size=round(0.84 * height, 2),
                    confidence=q,
                    y=y + 0.3 * height,
                    vertical=False,
                )
                spans.append(s)
                issues.append(dict(code="option_reread", page=page.number + 1, box=box))
            if s["id"] in claimed:
                continue
            obj["choice"] = dict(
                id=s["id"], text=s["text"], size=round(0.83 * height, 2)
            )
            obj["ids"].append(s["id"])
            claimed.add(s["id"])


def numeric_axes(page, spans, protected, em):
    """Locate a printed number line using aligned numeric ticks and a repeated stroke pattern."""
    numbers = [
        s
        for s in spans
        if s["source"] == "ocr"
        and re.fullmatch(r"[-−]?\d{1,3}", s["text"])
        and not s.get("expr")
        and not any(inside(s, r) for r in protected)
    ]
    if len(numbers) < 2:
        return
    z = 3
    if page.rect.get_area() * z * z > 10_000_000:
        return
    im = raster(page, page.rect, z)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    mask = np.uint8(gray < 155)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, w, h, _ in stats[1:]:
        if w < em * z * 9 or not em * 0.24 * z < h < em * 1.4 * z or w < 10 * h:
            continue
        a, b, c, d = map(float, (x / z, y / z, (x + w) / z, (y + h) / z))
        region = [a, b, c, d + em * 1.55]
        if any(overlap(region, r) > 0.05 for r in protected):
            continue
        labels = [v for v in numbers if inside(v, region)]
        if len(labels) < 2:
            continue
        strip = mask[y : y + h, x : x + w]
        counts = strip.sum(0)
        tall = np.flatnonzero(counts > max(h * 0.52, np.median(counts) * 1.8))
        if not len(tall):
            continue
        ticks = [
            (x + g.mean()) / z
            for g in np.split(tall, np.where(np.diff(tall) > 2)[0] + 1)
            if len(g) >= 1
        ]
        if len(ticks) < 4:
            continue
        intervals = np.diff(ticks)
        pitch = np.median(intervals)
        if pitch < em or sum(abs(intervals - pitch) < pitch * 0.13) < max(
            3, len(intervals) - 2
        ):
            continue
        if not all(
            min(abs(t - (s["box"][0] + s["box"][2]) / 2) for t in ticks) < em * 0.6
            for s in labels
        ):
            continue
        box = rounded(
            (fitz.Rect(a - 0.9, b - 1, c + 0.9, max(v["box"][3] for v in labels) + 1))
            & page.rect
        )
        if any(inside(s, box) and s not in labels for s in spans):
            continue
        yield box


def missed_diagrams(page, layout, spans, protected):
    """Use connected linework to confirm ambiguous layout boxes with short labels."""
    for d in layout:
        if d["type"] not in ("image", "chart") or d["score"] < 0.5:
            continue
        r = fitz.Rect(d["box"])
        if (
            min(r.width, r.height) < 15
            or overlap(page.rect, r) > 0.18
            or r.get_area() > 130_000
            or any(max(overlap(r, b), overlap(b, r)) > 0.1 for b in protected)
        ):
            continue
        labels = [s for s in spans if inside(s, r)]
        if not labels or any(s["source"] != "ocr" or s.get("expr") for s in labels):
            continue
        # A row of tick labels can be read as one very long string. A chart title
        # or category legend must sit at the edge and have numeric ticks nearby.
        chart = d["type"] == "chart" and (
            sum(s["text"].isdigit() for s in labels) >= 4
            or sum(bool(re.fullmatch(r"\d+(?:\.\d+)?[%％]", s["text"])) for s in labels)
            >= 2
        )

        def valid(s):
            t = s["text"].strip()
            cy = (s["box"][1] + s["box"][3]) * 0.5
            edge = min(cy - r.y0, r.y1 - cy) < r.height * 0.15
            if re.search(r"[。？！：；，,=（）()]", t):
                return False
            if edge and len(t) <= 60 and re.fullmatch(r"\d{8,60}", "".join(t.split())):
                return True
            if edge and chart and len(t) <= 28 and re.search(r"\d", t):
                return True
            return len(t) <= 10 and len(re.findall("[一-鿿]", t)) <= 4

        if not all(valid(s) for s in labels):
            continue
        if any(
            other["type"] in ("table", "text", "doc_title", "display_formula")
            and other["score"] > 0.7
            and overlap(other["box"], r) > 0.6
            for other in layout
        ):
            continue
        padded = r + (-1.25, -1.25, 1.25, 1.25)
        for s in labels:
            padded |= fitz.Rect(s["box"])
        padded &= page.rect
        if (
            not (r + (-6, -6, 6, 6)).contains(padded)
            or any(overlap(padded, b) > 0.09 for b in protected)
            or any(s not in labels and overlap(s["box"], padded) > 0.2 for s in spans)
        ):
            continue
        gray = cv2.cvtColor(raster(page, padded, 4), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        stats = cv2.connectedComponentsWithStats(np.uint8(gray < 170))[2][1:]
        if not any(
            b > h * 0.50 and a > w * 0.32 and a * b > h * w * 0.24
            for x, y, a, b, area in stats
        ):
            continue
        yield rounded(padded)

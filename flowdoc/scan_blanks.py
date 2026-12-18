"""Recover a printed solid triangle over an otherwise empty horizontal rule.

The caller supplies the page used for OCR, after any verified PDF appearance
separation. A line alone, OCR alone or a triangle without a nearby text
baseline cannot introduce a character.
"""

from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .parse import overlap, rounded


def _triangle(mask):
    """Intersection over union with a filled, symmetric, tip-up silhouette."""
    h, w = mask.shape
    if not 0.75 <= w / h <= 1.55 or not 0.4 <= mask.mean() <= 0.65:
        return 0.0
    y, x = np.ogrid[:h, :w]
    triangle = np.abs((x + 0.5) / w - 0.5) * 2 <= (y + 0.5) / h
    return float((mask & triangle).sum() / (mask | triangle).sum())


def _detect(page, em):
    # Normalize to glyph size and bound the size of the component label map.
    scale = min(32 / em, 3200 / max(page.rect.width, page.rect.height))
    unit = em * scale
    if unit < 12:
        return
    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False
    )
    if not pix.width or not pix.height:
        return
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, y, w, h, a = stats.T
    # Long straight strokes with nearly uniform thickness. Exclude rules
    # joined to text, vertical gridlines, arrows and other intersections.
    rules = np.flatnonzero(
        (w >= 2 * unit) & (h <= 0.18 * unit) & (w >= 14 * h) & (a >= 0.68 * w * h)
    )

    def rect(i):
        left = (pix.x + int(x[i])) / scale
        top = (pix.y + int(y[i])) / scale
        return fitz.Rect(left, top, left + int(w[i]) / scale, top + int(h[i]) / scale)

    for rule in rules:
        if rule == 0:
            continue
        left, top, width = map(int, stats[rule, :3])
        right = left + width
        # Look immediately above the stroke. A second meaningful mark,
        # including a pen stroke, makes this an ambiguous writing field.
        strip = labels[max(0, top - round(1.35 * unit)) : top, left:right]
        ids, mass = np.unique(strip[strip != 0], return_counts=True)
        hits = ids[mass >= 0.055 * unit**2]
        if len(hits) != 1:
            continue
        i = hits[0]
        if not (
            0.45 * unit <= h[i] <= 1.25 * unit
            and 0 <= top - y[i] - h[i] <= 0.45 * unit
            and left <= x[i]
            and x[i] + w[i] <= right
        ):
            continue
        if (mass.sum() - mass[ids == i][0]) > 0.08 * unit**2:
            continue
        shape = labels[y[i] : y[i] + h[i], x[i] : x[i] + w[i]] == i
        score = _triangle(shape)
        if score >= 0.8:
            yield rect(rule), rect(i), score


def _plain(s):
    return (
        s.get("source") == "ocr"
        and s.get("size", 0) > 0
        and not any(
            s.get(k) for k in ("expr", "parts", "system", "lead", "vertical", "hidden")
        )
        and s.get("method") != "scan_blank"
    )


def _anchor(span, bar, marker):
    if not _plain(span) or span.get("confidence", 0) < 0.85:
        return False
    size = span["size"]
    if (
        not 0.45 * size <= marker.height <= 1.35 * size
        or abs(marker.y1 - span["y"]) > 0.45 * size
    ):
        return False
    # An ordinary baseline has to end or begin at one of the rule's ends.
    left, _, right, _ = span["box"]
    return (
        any(c.isalnum() for c in span["text"])
        and min(abs(bar.x0 - right), abs(bar.x1 - left)) <= size
    )


def recover(page, spans, layout, issues):
    """Tag an existing, unambiguous marker or add an unclaimed source mark."""
    sizes = [s["size"] for s in spans if _plain(s)]
    if not sizes:
        return spans
    blocked = [
        d["box"]
        for d in layout
        if d["type"]
        in {
            "table",
            "image",
            "chart",
            "seal",
            "display_formula",
            "inline_formula",
            "figure_title",
            "header_image",
            "footer_image",
        }
    ]
    for bar, marker, score in _detect(page, median(sizes)):
        if any(overlap(marker, b) or overlap(bar, b) > 0.1 for b in blocked):
            continue
        hits = [
            s for s in spans if not s.get("hidden") and overlap(marker, s["box"]) > 0.05
        ]
        if hits:
            # A single already recognized symbol may receive underline
            # metadata. Never overwrite a reading, even an uncertain one.
            if len(hits) != 1:
                continue
            item = hits[0]
            if (
                not _plain(item)
                or item["text"].count("▲") != 1
                or overlap(marker, item["box"]) < 0.8
                or item.get("blank_rules")
                or abs(item["y"] - marker.y1) > 0.45 * item["size"]
            ):
                continue
            index = item["text"].index("▲")
        else:
            anchors = [s for s in spans if _anchor(s, bar, marker)]
            if not anchors or any("▲" in s["text"] for s in anchors):
                continue
            # A separate OCR box in the field may already represent the
            # marker with a shifted or incorrect reading. Leave it untouched.
            field = fitz.Rect(bar.x0, marker.y0, bar.x1, bar.y1)
            if any(
                overlap(s["box"], field) > 0.5 for s in spans if not s.get("hidden")
            ):
                continue
            anchor = min(anchors, key=lambda s: abs(s["y"] - marker.y1))
            item = {
                "id": f"{page.number + 1}:scan_blank.{len(issues)}",
                "method": "scan_blank",
                "text": "▲",
                "source": "ocr",
                "box": rounded(marker),
                "size": anchor["size"],
                "y": anchor["y"],
                "vertical": False,
                "confidence": round(min(score, anchor["confidence"]), 4),
                "anchor_id": anchor["id"],
            }
            spans.append(item)
            index = 0
        extent = (index, index + 1)
        evidence = {
            "range": extent,
            "box": rounded(bar),
            "marker": rounded(marker),
            "shape_iou": round(score, 4),
        }
        item["blank_ranges"] = [extent]
        item["blank_rules"] = [evidence]
        issues.append(
            {
                "code": "scan_blank",
                "page": page.number + 1,
                "box": rounded(bar),
                "ids": [item["id"]],
                "added": item.get("method") == "scan_blank",
            }
        )
    return spans

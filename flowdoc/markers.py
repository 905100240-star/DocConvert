"""Locate answer marks attached to text. Require measured ink and independent label reads."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .answers import label
from .inference import raster
from .parse import inside, overlap, rounded


def triangle(mask):
    """Density should rise steadily from the apex to the base."""
    if min(mask.shape) < 8:
        return False
    profile = np.array([row.mean() for row in np.array_split(mask, 9)])
    return bool(
        profile[0] < 0.18
        and profile[-1] > 0.49
        and 0.22 < profile.mean() < 0.54
        and np.std(profile) > 0
        and np.corrcoef(profile, np.arange(9))[0, 1] > 0.935
    )


def ring(page, models, cx, y, em):
    # Centre using the lower ring, which is occasionally off-centre with the line.
    z = 7
    r = fitz.Rect(cx - em * 0.78, y, cx + em * 0.78, y + em * 0.98) & page.rect
    if r.width < em or r.height < em * 0.8:
        return
    gray = cv2.cvtColor(raster(page, r, z), cv2.COLOR_RGB2GRAY)
    mask = np.uint8(gray < 165)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    circles = [
        (x + w / 2, h)
        for x, b, w, h, a in stats[1:]
        if 0.57 * em * z < w < 1.11 * em * z
        and 0.57 * em * z < h < 1.1 * em * z
        and abs(x + w / 2 - gray.shape[1] / 2) < em * z * 0.39
    ]
    if not circles:
        return
    x = (int(r.x0 * z) + float(circles[0][0])) / z
    readings = []
    for h in (4.05, 3.72, 4.37):
        size = em * h
        v = label(page, models, x - size / 2, y, size)
        if v:
            readings.append(v)
        if len(readings) >= 2 and readings[0] == readings[1]:
            return v
    if len(readings) == 1:
        vals = [
            models.recognize(raster(page, [x - u * em, y, x + u * em, y + em], 8))[0]
            for u in (0.48, 0.55, 0.61)
        ]
        if vals.count(readings[0]) >= 2:
            return readings[0]


def recover_text_markers(page, spans, layout, models, issues):
    em = median([s["size"] for s in spans if s["size"] > 5] or [9])
    z = 4
    if page.rect.get_area() * z * z > 10_000_000 or not any(
        "▲" in s["text"] for s in spans
    ):
        return
    blocked = [
        d["box"]
        for d in layout
        if d["type"] in ("image", "table", "chart", "display_formula")
    ]
    mask = np.uint8(cv2.cvtColor(raster(page, page.rect, z), cv2.COLOR_RGB2GRAY) < 150)
    strokes = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((1, max(5, int(1.6 * em * z))), np.uint8)
    )
    for x, y, w, h, area in cv2.connectedComponentsWithStats(strokes)[2][1:]:
        if not 2.4 * em * z < w < 11.5 * em * z or h > em * z * 0.20:
            continue
        cx = float((x + w / 2) / z)
        bottom = float((y + h) / z)
        if bottom < em * 1.27:
            continue
        rect = fitz.Rect(
            float(x / z), bottom - em * 1.11, float((x + w) / z), bottom + em * 0.85
        )
        if any(overlap(rect, r) > 0.1 for r in blocked) or any(
            s.get("expr") and overlap(rect, s["box"]) > 0.12 for s in spans
        ):
            continue
        lines = [
            s
            for s in spans
            if s["source"] == "ocr"
            and not s.get("expr")
            and s.get("method") != "prose_slots"
            and re.search("[一-鿿]", s["text"])
            and abs(sum(s["box"][1::2]) / 2 - bottom + em * 0.54) < em * 0.46
        ]
        left = [
            s
            for s in lines
            if s["box"][0] < rect.x0
            and rect.x0 - 0.4 * em < s["box"][2] < rect.x1 + 0.5 * em
        ]
        if len(left) != 1:
            continue
        owner = left[0]
        prefix = re.fullmatch(
            r"(.+?[一-鿿])\s*(?:[（(]\s*▲?\s*[）)]?)?\s*", owner["text"]
        )
        if not prefix or (owner["box"][2] > cx and owner["text"] == prefix[1]):
            continue
        top = round((bottom - 1.16 * em) * z)
        end = round((bottom - 0.15 * em) * z)
        if not any(
            triangle(
                mask[
                    top + t : end + t,
                    round((cx - 0.55 * em) * z) : round((cx + 0.55 * em) * z),
                ]
            )
            for t in (0, -1, -2)
        ):
            continue
        tag = ring(page, models, cx, bottom, em)
        if not tag:
            issues.append(
                dict(page=page.number + 1, code="marker_uncertain", box=rounded(rect))
            )
            continue
        children = [s for s in spans if s is not owner and inside(s, rect)]
        if any(
            s["source"] != "ocr"
            or s.get("expr")
            or s["text"]
            not in (
                tag,
                "?",
                f"({ord(tag) - ord('①') + 1})",
                str(ord(tag) - ord("①") + 1),
            )
            for s in children
        ):
            continue
        right = [
            s
            for s in lines
            if s is not owner
            and abs(s["box"][0] - rect.x1) < em * 1.4
            and s["text"].startswith((")", "）"))
        ]
        if len(right) > 1:
            continue
        suffix = right[0]["text"][1:] if right else ""
        new = prefix[1] + "(▲)" + tag + suffix
        initial = [dict(owner)] + children + right
        for v in children + right:
            if v in spans:
                spans.remove(v)
        owner.update(
            text=new,
            method="prose_slots",
            initial=initial,
            box=rounded(
                [
                    owner["box"][0],
                    owner["box"][1],
                    right[0]["box"][2] if right else rect.x1,
                    owner["box"][3],
                ]
            ),
        )
        issues.append(dict(page=page.number + 1, code="answer_ring", box=rounded(rect)))
    # Candidate marks must have actual bracket or glyph evidence.
    for s in spans[:]:
        if (
            s not in spans
            or s.get("expr")
            or s.get("method") == "prose_slots"
            or s["source"] != "ocr"
        ):
            continue
        end = re.search(r"[（(]\s*([）)]?)$", s["text"])
        # A nearby parenthesis can be a detached part of the same mark.
        # A prose suffix, in any language, is not evidence of a missing slot.
        if not end and not any(
            v is not s
            and v["source"] == "ocr"
            and not v.get("expr")
            and v["text"].strip() in ("(", ")", "（", "）", "▲")
            and 0 <= v["box"][0] - s["box"][2] <= 2 * em
            and abs(v["box"][1] - s["box"][1]) < em / 2
            for v in spans
        ):
            continue
        x, y, u, v = s["box"]
        cy = (y + v) / 2
        if v - y > 1.75 * em:
            continue
        x0 = u - em * 1.8 if end and end[1] else u - em * 0.16 if end else u + em * 1.1
        for delta in np.arange(-0.7, 0.72, 0.10):
            mid = x0 + float(delta) * em
            rect = fitz.Rect(
                mid - em * 1.43, cy - em * 0.70, mid + em * 1.43, cy + em * 0.70
            )
            if not page.rect.contains(rect) or any(
                overlap(rect, r) > 0.15 for r in blocked
            ):
                continue
            if not triangle(
                mask[
                    round((cy - em * 0.53) * z) : round((cy + em * 0.47) * z),
                    round((mid - 0.55 * em) * z) : round((mid + 0.55 * em) * z),
                ]
            ):
                continue
            attached = [v for v in spans if v is not s and inside(v, rect)]
            if any(
                v.get("expr")
                or v["source"] != "ocr"
                or v["text"].strip() not in ("▲", "(", ")", "（", "）")
                for v in attached
            ):
                continue
            votes = [models.recognize(raster(page, rect, n))[0] for n in (5, 7)]
            if not all(re.search(r"[（(]\s*▲\s*[）)]", val) for val in votes):
                continue
            for a in attached:
                spans.remove(a)
            s.update(
                text=(s["text"][: end.start()] if end else s["text"])
                + ("(▲)" if end and end[0].startswith("(") else "（▲）"),
                method="triangle_marker",
                initial=[dict(s)] + attached,
                box=rounded(fitz.Rect(s["box"]) | rect),
            )
            issues.append(
                dict(code="triangle_marker", page=page.number + 1, box=rounded(rect))
            )
            break

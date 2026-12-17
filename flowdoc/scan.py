"""Targeted OCR retries and isolated stacked fractions in scanned text."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz


def gray(page, box, zoom=4):
    px = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom), clip=fitz.Rect(box), colorspace=fitz.csGRAY
    )
    return np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width)


def line(ocr, image):
    if ocr.engine is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr.engine = RapidOCR(
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            text_score=0.30,
            max_side_len=2304,
        )
    result, _ = ocr.engine(
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False
    )
    return result[0] if result else ("", 0.0)


def retry_lines(page, ocr, spans):
    for s in spans:
        r = fitz.Rect(s["box"])
        if (
            r.width < 9 * r.height
            or s["confidence"] > 0.8
            or len(s["text"]) * r.height * 1.5 > r.width
        ):
            continue
        text, score = line(ocr, gray(page, r))
        if score > 0.88 and len(text) > len(s["text"]) + 2:
            s["initial"] = [s["text"], s["confidence"]]
            s.update(text=text, confidence=round(float(score), 4))


def fraction(page, ocr, box):
    r = fitz.Rect(box)
    if not 7 <= r.height <= 38 or not 0.35 < r.width / r.height < 1.35:
        return
    image = gray(page, r, 10)
    ink = image < 150
    lo = int(0.4 * len(ink))
    hi = int(0.66 * len(ink))
    mid = int(ink[lo:hi].sum(1).argmax()) + lo
    idx = np.flatnonzero(ink[mid])
    if len(idx) < r.width * 3.2:
        return
    # A continuous fraction bar gives the x range and separates the digits.
    bar = max(np.split(idx, np.where(np.diff(idx) > 2)[0] + 1), key=len)
    if len(bar) < r.width * 3.2:
        return
    a = max(0, int(bar[0]) - 9)
    b = int(bar[-1]) + 10
    offset = max(4, round(0.04 * len(image)))
    one, u = line(ocr, image[: mid - offset, a:b])
    two, v = line(ocr, image[mid + offset :, a:b])
    if (
        not re.fullmatch(r"\d{1,3}", one)
        or not re.fullmatch(r"[1-9]\d{0,2}", two)
        or min(u, v) < 0.82
    ):
        return
    return one, two, float(min(u, v)), r.x0 + int(bar[0]) / 10, r.x0 + int(bar[-1]) / 10


def add_fractions(page, layout, ocr, spans, issues):
    for i, d in enumerate(layout):
        if d["type"] != "inline_formula" or d["score"] < 0.75:
            continue
        r = fitz.Rect(d["box"])
        result = fraction(page, ocr, r)
        if result is None:
            continue
        num, den, score, start, end = result
        y = (r.y0 + r.y1) / 2
        nearby = [
            s
            for s in spans
            if abs((s["box"][1] + s["box"][3]) / 2 - y) < r.height * 0.32
        ]
        if not nearby:
            continue
        hit = [
            s for s in nearby if s["box"][0] < end - 1.5 and s["box"][2] > start + 1.5
        ]
        if len(hit) > 1:
            continue
        previous = []
        if hit:
            old = hit[0]
            a, b, c, e = old["box"]
            if start - a > r.height and c - end > r.height:
                # Split a line only when both new crops confirm the original context.
                left = [a, b, start, e]
                right = [end, b, c, e]
                pre, p = line(ocr, gray(page, left))
                post, q = line(ocr, gray(page, right))

                def plain(t):
                    return "".join(ch for ch in t if ch.isalnum())

                if (
                    min(p, q) < 0.88
                    or not plain(old["text"]).startswith(plain(pre))
                    or not plain(old["text"]).endswith(plain(post))
                ):
                    continue
                spans.extend(
                    [
                        dict(
                            old,
                            id=old["id"] + "L",
                            box=left,
                            text=pre,
                            confidence=float(p),
                        ),
                        dict(
                            old,
                            id=old["id"] + "R",
                            box=right,
                            text=post,
                            confidence=float(q),
                        ),
                    ]
                )
            elif old["confidence"] > 0.6 or c - a > r.width * 1.8:
                continue
            previous.append(old)
            spans.remove(old)
        spans.append(
            dict(
                id=f"{page.number + 1}:fraction.{i}",
                box=d["box"],
                y=median(s["y"] for s in nearby),
                text=num + den,
                expr=f"[{num}/{den}]",
                size=round(r.height * 0.45, 2),
                confidence=score,
                source="ocr",
                vertical=False,
                initial=previous,
            )
        )
        issues.append(dict(code="fraction_review", page=page.number + 1, box=d["box"]))

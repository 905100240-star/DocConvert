"""Independent PP-OCRv6 detection pass for scan regions missed by OCRv4."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import overlap, rounded


def detect(page, models, side=1600):
    from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess

    width, height = page.rect.width, page.rect.height
    if min(width, height) <= 0 or max(width, height) > 50 * min(width, height):
        return []
    z = side / max(width, height)
    px = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False, colorspace=fitz.csRGB)
    im = np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width, 3)
    dst = tuple(max(32, round(s / 32) * 32) for s in (px.width, px.height))
    bgr = cv2.resize(im[:, :, ::-1], dst)
    # v6 expects ImageNet normalization on BGR, unlike RapidOCR's bundled v4.
    x = (bgr.astype("float32") / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32(
        [0.229, 0.224, 0.225]
    )
    out = models.run("det6/inference.onnx", x=x.transpose(2, 0, 1)[None])
    post = DBPostProcess(
        thresh=0.2, box_thresh=0.45, max_candidates=3000, unclip_ratio=1.4
    )
    boxes, _ = post(out, (px.height, px.width))
    regions = []
    for box in boxes:
        r = fitz.Rect(*(np.r_[box.min(axis=0), box.max(axis=0)] / z)) & page.rect
        if r.width >= 2 and r.height >= 2:
            regions.append(r)
    return sorted(regions, key=lambda r: (r.y0, r.x0))


def protected(layout):
    return [
        d["box"]
        for d in layout
        if d["score"] > 0.46
        and d["type"]
        in (
            "image",
            "chart",
            "table",
            "seal",
            "header_image",
            "footer_image",
            "display_formula",
            "inline_formula",
        )
    ]


def agrees(reads, rescue):
    t = "".join(reads[0][0].split())
    if not t or any("".join(v.split()) != t for v, q in reads):
        return False
    if min(q for v, q in reads) < (0.93 if rescue else 0.95):
        return False
    if rescue:
        return bool(re.search(r"[一-鿿]{2}|[a-zA-Z]{3}", t))
    return len(re.findall("[一-鿿]", t)) >= 3 and not re.search(
        r"[@=×÷]|https?://|[A-Za-z]{3}", t
    )


def form_symbols(page, r, reads, spans):
    """Two short form labels flank a solid mark and a grid of example marks."""
    from .scan_math_regions import components, extent

    t = reads[0][0].strip()
    labels = re.fullmatch(r"([一-鿿]{2,6}[:：])([一-鿿]{2,6}[:：])", t)
    if not labels or any(s.strip() != t or q < 0.92 for s, q in reads) or r.height > 35:
        return
    nearby = [
        s
        for s in spans
        if s["source"] == "ocr"
        and not s.get("parts")
        and not s.get("expr")
        and s["confidence"] < 0.78
        and abs(s["box"][0] - r.x1) < 0.45 * r.height
        and abs(s["box"][1] - r.y0) < 0.65 * r.height
        and 1.6 * r.height < s["box"][2] - s["box"][0] < 6 * r.height
    ]
    if len(nearby) != 1:
        return
    item = nearby[0]
    area = fitz.Rect(
        r.x0 - 1, r.y0 - 0.45 * r.height, item["box"][2] + 2, r.y1 + 0.55 * r.height
    )
    ink = components(page, area, z=5)
    marks = [
        v
        for v in ink
        if 0.35 * r.height < v.height < 0.82 * r.height
        and 0.73 * r.height < v.width < 1.35 * r.height
    ]
    dark = [
        v
        for v in marks
        if r.x0 + 0.21 * r.width < v.x0 < v.x1 < r.x1 - 0.17 * r.width
        and (raster(page, v, 5).min(axis=2) < 165).mean() > 0.86
    ]
    right = [v for v in marks if v.x0 >= r.x1 - 0.16 * r.height]
    if len(dark) != 1 or not 4 <= len(right) <= 10:
        return
    panel = extent(right)
    if panel.height < r.height or any(
        overlap(v["box"], panel) > 0.08 for v in spans if v is not item
    ):
        return
    if sum(v.y1 < (panel.y0 + panel.y1) * 0.5 for v in right) < 2:
        return
    if sum(v.y0 > (panel.y0 + panel.y1) * 0.5 - 0.5 for v in right) < 2:
        return
    # Keep the CJK labels as live text. Only the verified marks become pictures.
    return item, [
        dict(text=labels[1]),
        dict(text="", icon=rounded(dark[0])),
        dict(text=labels[2]),
        dict(text="", icon=rounded(panel)),
    ]


def supplement(page, spans, layout, models, issues, regions, *, rescue=False):
    """Only add unowned lines. A second view must agree, including digits."""
    blocked = protected(layout)
    sizes = [
        s["box"][3] - s["box"][1]
        for s in spans
        if len(s["text"]) >= 5 and not s.get("vertical")
    ]
    em = median(sizes) if sizes else 12
    budget = 180 if rescue else 20
    attempted = {}
    existing = [s["box"] for s in spans] + blocked
    # Use a vectorized intersection test, including the case where a big
    # proposal would swallow an already detected short word.
    boxes = np.array(existing, dtype=float).reshape(-1, 4)
    for i, r in enumerate(regions):
        if (
            r.width < 1.75 * r.height
            or not 4 <= r.height <= min(100, max(36, em * 2.1))
            or r.width > 64 * r.height
        ):
            continue
        if not rescue and (
            r.y0 > page.rect.height * 0.967 or r.y1 < page.rect.height * 0.022
        ):
            continue
        if len(boxes):
            area = np.maximum(
                0, np.minimum(boxes[:, 2:], r[2:]) - np.maximum(boxes[:, :2], r[:2])
            ).prod(axis=1)
            if np.any(
                area
                > 0.09
                * np.minimum((boxes[:, 2:] - boxes[:, :2]).prod(axis=1), r.get_area())
            ):
                continue
        if budget <= 0:
            issues.append(dict(code="coverage_limit", page=page.number + 1))
            break
        budget -= 1
        pad = min(1.5, r.height * 0.08)
        reads = [
            models.recognize(
                raster(page, (r + (-d, -d, d, d)) & page.rect, min(z, 64 / r.height))
            )
            for d, z in ((0, 4), (pad, 5))
        ]
        t = "".join(reads[0][0].split())
        legend = form_symbols(page, r, reads, spans)
        if legend:
            item, parts = legend
            item.update(
                initial=[item.copy()],
                box=rounded(r | fitz.Rect(parts[-1]["icon"])),
                parts=parts,
                method="form_symbols",
                text=t,
                size=round(0.7 * r.height, 2),
                y=round(r.y1 - 0.14 * r.height, 2),
                readings=reads,
                confidence=min(q for v, q in reads),
            )
            boxes = np.vstack((boxes, item["box"]))
            issues.append(
                dict(
                    page=page.number + 1,
                    code="recovered_line",
                    box=item["box"],
                    detector="det6",
                )
            )
            continue
        if not agrees(reads, rescue):
            attempted[i] = reads
            if len(re.findall("[一-鿿]", t)) >= 3 and reads[0][1] > 0.82:
                issues.append(
                    dict(
                        page=page.number + 1,
                        code="coverage_uncertain",
                        box=rounded(r),
                        detector="det6",
                    )
                )
            continue
        if any(
            t in "".join(s["text"].split())
            and abs(r.y1 - s["box"][3]) < 0.8 * r.height
            and abs(r.x0 - s["box"][0]) < r.width
            for s in spans
        ):
            attempted[i] = None  # already rejected as an adjacent duplicate
            continue
        spans.append(
            dict(
                id=f"{page.number + 1}:det6.{i}",
                source="ocr",
                text=reads[0][0].strip(),
                box=rounded(r),
                size=round(0.84 * r.height, 2),
                y=round(r.y1 - 0.14 * r.height, 2),
                vertical=False,
                confidence=min(q for v, q in reads),
                method="det6_line",
                readings=reads,
            )
        )
        boxes = np.vstack((boxes, rounded(r)))
        issues.append(
            dict(
                page=page.number + 1,
                code="recovered_line",
                box=rounded(r),
                detector="det6",
            )
        )
    if not rescue and budget and isinstance(regions, (list, tuple)):
        from .scan_rescue import bridge

        bridge(page, spans, layout, models, issues, regions, blocked, attempted, budget)

"""Measure actual watermark paint in a locally rendered Word document.

Read-only audit. Only an in-memory copy of one rendered page is modified.
The DOCX, the rendered PDF and the original PDF remain unchanged.
"""

import hashlib
from collections import Counter, defaultdict
from functools import cache
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import pymupdf as fitz


def _pngs(path, wanted):
    # No document relationship is followed. Only a PNG matching the source
    # digest already verified in the DOCX is eligible.
    media = {}
    with ZipFile(path) as archive:
        for item in archive.infolist():
            if not item.filename.startswith(
                "word/media/"
            ) or not item.filename.lower().endswith(".png"):
                continue
            content = archive.read(item)
            key = hashlib.sha256(content).hexdigest()
            if key in wanted:
                media[key] = content
            if len(media) == len(wanted):
                break
    return media


def _identity(doc, info, target):
    """An opaque rectangle in the right place is not evidence of a watermark."""
    xref = info["xref"]
    if not xref or (info["height"], info["width"]) != target.shape[:2]:
        return False
    kind, ref = doc.xref_get_key(xref, "SMask")
    if kind != "xref":
        return False
    mask = fitz.Pixmap(doc, int(ref.split()[0]))
    if mask.n != 1 or (mask.height, mask.width) != target.shape[:2]:
        return False
    alpha = np.frombuffer(mask.samples_mv, np.uint8).reshape(mask.height, mask.width)
    if not np.array_equal(alpha, target[:, :, 3]):
        return False
    pixels = fitz.Pixmap(doc, xref)
    if not pixels.colorspace or pixels.colorspace.n != 3:
        return False
    image = np.frombuffer(pixels.samples_mv, np.uint8).reshape(
        mask.height, mask.width, pixels.n
    )
    active = alpha > 0
    # Conversion in and out of premultiplied RGB can move a channel one
    # level. Demand exact alpha and a maximum one-level colour difference.
    return bool(
        active.any() and cv2.absdiff(image[active, :3], target[active, :3]).max() <= 1
    )


def _mask_key(alpha):
    return alpha.shape, hashlib.sha256(alpha.tobytes()).digest()


def _other_pages(document):
    # Build only after a local miss. Index masks once so that a long, fully
    # flattened render doesn't cause a full document scan for every page.
    by_mask = defaultdict(list)
    for page in document:
        for info in page.get_image_info(xrefs=True):
            xref = info["xref"]
            if not xref or info["width"] * info["height"] > 4_000_000:
                continue
            kind, ref = document.xref_get_key(xref, "SMask")
            if kind != "xref":
                continue
            mask = fitz.Pixmap(document, int(ref.split()[0]))
            if mask.n != 1:
                continue
            a = np.frombuffer(mask.samples_mv, np.uint8).reshape(
                mask.height, mask.width
            )
            by_mask[_mask_key(a)].append((page.number, info))
    return by_mask


def _at_position(box, page, declared, layer):
    # Compare relative corners in the two page coordinate systems. Allow
    # for rounding of up to 1% of the shorter side of the source image.
    r = fitz.Rect(layer["box"]) * fitz.Matrix(
        page.rect.width / declared["width"], page.rect.height / declared["height"]
    )
    tolerance = min(r.width, r.height) * 0.01
    return max(abs(x - y) for x, y in zip(box, r)) <= tolerance


def _field(page, rect, zoom):
    pix = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom), clip=rect, colorspace=fitz.csRGB, alpha=False
    )
    return (
        np.frombuffer(pix.samples, np.uint8)
        .reshape(pix.height, pix.width, 3)
        .astype(np.int16)
    )


def _measure(document, index, info, target):
    """Measure source-over support by differencing with an unmarked rendering.

    Exclude mixed edge pixels and intrinsically low-contrast ink. Count a
    pixel only when its observed RGB displacement is closer to the expected
    overlay than to an unchanged background (within half the signal).
    """
    rect = fitz.Rect(info["bbox"])
    if rect.is_empty or not document[index].rect.contains(rect):
        return {"status": "uncertain", "reason": "clipped"}
    zoom = min(3, 1200 / max(rect.width, rect.height))
    with fitz.open() as scratch:
        scratch.insert_pdf(
            document, from_page=index, to_page=index, links=False, widgets=False
        )
        page = scratch[0]
        # Object numbers change on copy. Match again and avoid touching a
        # shared object rendered at multiple positions on the same sheet.
        images = page.get_image_info(xrefs=True)
        hits = [
            i
            for i in images
            if tuple(i["bbox"]) == tuple(rect) and _identity(scratch, i, target)
        ]
        if len(hits) != 1 or sum(i["xref"] == hits[0]["xref"] for i in images) != 1:
            return {"status": "uncertain", "reason": "shared_resource"}
        shown = _field(page, rect, zoom)
        if not np.array_equal(shown, _field(document[index], rect, zoom)):
            return {"status": "uncertain", "reason": "copy_differs"}
        page.delete_image(hits[0]["xref"])
        revised = scratch.reload_page(page)
        if any(
            _identity(scratch, i, target) for i in revised.get_image_info(xrefs=True)
        ):
            return {"status": "uncertain", "reason": "removal_unconfirmed"}
        background = _field(revised, rect, zoom)
    tile = cv2.resize(
        target, (shown.shape[1], shown.shape[0]), interpolation=cv2.INTER_AREA
    )
    alpha = tile[:, :, 3]
    core = cv2.erode(
        np.uint8(alpha > alpha.max() / 2), np.ones((3, 3), np.uint8)
    ).astype(bool)
    if not core.any():
        return {"status": "uncertain", "reason": "thin_ink"}
    delta = shown[core] - background[core]
    expected = (
        (tile[core, :3] - background[core]) * alpha[core, None].astype(np.float32) / 255
    )
    contrast = np.abs(expected).max(axis=1)
    # A few 8-bit channel levels can differ due to renderer quantisation.
    evidence = contrast >= 4
    count = int(evidence.sum())
    if count < max(1, len(delta) // 2):
        return {
            "status": "uncertain",
            "reason": "low_contrast",
            "evidence_pixels": count,
        }
    hits = np.abs(expected - delta).max(axis=1) < contrast * 0.5
    fraction = float(hits[evidence].mean())
    # Report intermediate support explicitly. It can represent partial
    # occlusion, font overlap or rasterisation differences.
    if fraction >= 0.75:
        status, reason = "visible", "paint_matches"
    elif fraction <= 0.10:
        status, reason = "obscured", "little_visible_ink"
    else:
        status, reason = "uncertain", "partial_support"
    return {
        "status": status,
        "reason": reason,
        "evidence_pixels": count,
        "visible_fraction": round(fraction, 5),
    }


def _check(document, index, declared, layer, data, unique, other_pages):
    if not data:
        return {"status": "uncertain", "reason": "missing_media"}
    target = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if target is None or target.ndim != 3 or target.shape[2] != 4:
        return {"status": "uncertain", "reason": "missing_alpha"}
    target = target[:, :, [2, 1, 0, 3]]
    if index >= len(document):
        return {"status": "misplaced", "reason": "page_missing"}
    page = document[index]
    if page.rotation:
        return {"status": "uncertain", "reason": "rotation"}
    matches = [
        v for v in page.get_image_info(xrefs=True) if _identity(document, v, target)
    ]
    if len(matches) > 1:
        return {"status": "uncertain", "reason": "repeated_image"}
    if not matches:
        # A different page containing a unique mark is positive evidence of
        # displacement. Absence of an XObject alone can also mean flattening.
        if unique:
            for number, info in other_pages().get(_mask_key(target[:, :, 3]), []):
                if number != index and _identity(document, info, target):
                    return {
                        "status": "misplaced",
                        "reason": "different_page",
                        "rendered_page": number + 1,
                    }
        return {"status": "uncertain", "reason": "not_separable"}
    info = matches[0]
    if not _at_position(info["bbox"], page, declared, layer):
        return {"status": "misplaced", "reason": "different_box"}
    sx, xy, yx, sy, _, _ = info["transform"]
    if xy or yx or sx <= 0 or sy <= 0:
        return {"status": "uncertain", "reason": "transformed"}
    return _measure(document, index, info, target)


_ERRORS = (
    OSError,
    RuntimeError,
    KeyError,
    ValueError,
    IndexError,
    TypeError,
    OverflowError,
    cv2.error,
    BadZipFile,
)


def check_visibility(ir, docx_path, rendered_pdf_path):
    """Audit only watermark declarations. A non-match requests manual review."""
    targets = [
        (i, p, layer)
        for i, p in enumerate(ir["pages"])
        for layer in p.get("scan_layers", [])
        if layer["kind"] == "watermark"
    ]
    counts = Counter(layer["sha256"] for _, _, layer in targets)
    details = []
    if targets:
        try:
            media = _pngs(docx_path, counts)
            with fitz.open(rendered_pdf_path) as document:

                @cache
                def other_pages():
                    return _other_pages(document)

                for index, page, layer in targets:
                    key = layer["sha256"]
                    try:
                        result = _check(
                            document,
                            index,
                            page,
                            layer,
                            media.get(key),
                            counts[key] == 1,
                            other_pages,
                        )
                    except _ERRORS:
                        result = {"status": "uncertain", "reason": "unsupported_render"}
                    details.append({"page": index + 1, **result})
        except _ERRORS:
            details = [
                {"page": i + 1, "status": "uncertain", "reason": "unavailable_render"}
                for i, _, _ in targets
            ]
    states = Counter(v["status"] for v in details)
    review = sorted({v["page"] for v in details if v["status"] != "visible"})
    report = {k: states[k] for k in ("visible", "obscured", "misplaced", "uncertain")}
    report.update(total=len(targets), review_pages=review, details=details)
    ir.setdefault("quality", {})["layer_visibility"] = report
    issues = ir.setdefault("issues", [])
    issues[:] = [
        item for item in issues if item.get("code") != "layer_visibility_review"
    ]
    issues.extend(
        {"code": "layer_visibility_review", **v}
        for v in details
        if v["status"] != "visible"
    )
    return report

"""Recognise printed QR geometry without decoding, following or rewriting its data.

Only scanner-like, axis-aligned source bitmaps are eligible. All coordinates
are measured in the image first, then transformed into the current page.
"""

from io import BytesIO

import cv2
import numpy as np
import pymupdf as fitz

from .parse import inside, overlap, rounded

# QR locator geometry is independent of the symbol version and payload.
_DISTANCE = np.max(np.abs(np.indices((7, 7)) - 3), axis=0)
_FINDER = _DISTANCE != 2


def _modules(ink, rect, n):
    """Nearest centre of each module. No interpolation of the exported image."""
    x, y, r, b = rect
    k = (np.arange(n) + 0.5) / n
    return ink[np.ix_((y + (b - y) * k).astype(int), (x + (r - x) * k).astype(int))]


def _locators(ink):
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for i, c in enumerate(contours):
        j = hierarchy[0, i, 2]
        if j < 0 or hierarchy[0, j, 2] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # At least two source pixels per module for all seven stripes.
        if min(w, h) < 14 or min(w, h) < 0.85 * max(w, h):
            continue
        rect = (x, y, x + w, y + h)
        pattern = _modules(ink, rect, 7)
        if np.count_nonzero(pattern != _FINDER) > 2:
            continue
        found.append((x + w / 2, y + h / 2, (w + h) / 14, rect))
        if len(found) > 96:
            return []  # pathologically repetitive artwork
    return found


def _grid(ink, rect, unit, flip_x, flip_y):
    """Three locator rings alone could be artwork. Check actual QR grid stripes."""
    x, y, r, b = rect
    side = ((r - x) + (b - y)) / 2
    if abs((r - x) - (b - y)) > unit:
        return
    # Versions 1..40 have 21..177 modules, in increments of four.
    lengths = sorted(range(21, 178, 4), key=lambda n: abs(side / n - unit))
    for n in lengths:
        if abs(side / n - unit) > unit * 0.12:
            break
        bits = _modules(ink, rect, n)
        if flip_x:
            bits = bits[:, ::-1]
        if flip_y:
            bits = bits[::-1, :]
        corners = [bits[:8, :8], bits[:8, :-9:-1], bits[:-9:-1, :8]]
        if any(
            np.count_nonzero(c[:7, :7] != _FINDER) > 2 or c[7, :].any() or c[:, 7].any()
            for c in corners
        ):
            continue
        timing = np.arange(8, n - 8) % 2 == 0
        if any((row == timing).mean() < 0.9 for row in (bits[6, 8:-8], bits[8:-8, 6])):
            continue
        # Payload must contain distributed markings, not just three locators.
        if not 0.16 < bits[9:, 9:].mean() < 0.84:
            continue
        return side / n


def _candidates(ink):
    points = _locators(ink)
    for x, y, u, a in points:
        across = [
            (x1, b)
            for x1, y1, v, b in points
            if abs(y - y1) < u / 2 and abs(x1 - x) > u * 10 and abs(u - v) < u * 0.15
        ]
        down = [
            (y2, c)
            for x2, y2, v, c in points
            if abs(x - x2) < u / 2 and abs(y2 - y) > u * 10 and abs(u - v) < u * 0.15
        ]
        for x1, b in across:
            for y2, c in down:
                if abs(abs(x - x1) - abs(y - y2)) > u:
                    continue
                rect = (
                    min(a[0], b[0]),
                    min(a[1], c[1]),
                    max(a[2], b[2]),
                    max(a[3], c[3]),
                )
                unit = _grid(ink, rect, u, x1 < x, y2 < y)
                if unit:
                    yield rect, unit


def _quiet(ink, rect, unit):
    # Leave paper outside the crop, including on a single-code sheet.
    h, w = ink.shape
    x, y, r, b = rect
    margin = min(x, y, w - r, h - b)
    first = max(1, round(unit * 0.65))
    for pad in range(min(round(unit * 2), margin - first), first - 1, -1):
        strips = [
            ink[y - pad : y, x - pad : r + pad],
            ink[b : b + pad, x - pad : r + pad],
            ink[y:b, x - pad : x],
            ink[y:b, r : r + pad],
        ]
        if all(s.mean() <= 0.04 for s in strips):
            return x - pad, y - pad, r + pad, b + pad


def _visible(page, info, box, crop, im):
    """Confirm the entire source crop is actually painted in the current page.

    Reject additional content (including annotations) and require identical
    rendered pixels at the bitmap's own scale. This also checks clipping,
    opacity and source resources reused behind another image.
    """
    x, y, r, b = crop
    h, w = im.shape[:2]
    sx, _, _, sy, x0, y0 = info["transform"]
    large = overlap(page.rect, box) > 0.5
    # Keep an actual margin on every side, including clipped placements.
    if large and not (
        page.rect.x0 < box[0]
        and page.rect.y0 < box[1]
        and page.rect.x1 > box[2]
        and page.rect.y1 > box[3]
    ):
        return False
    area = page.rect if large else fitz.Rect(box)
    ops = [
        kind
        for kind, bounds in page.get_bboxlog()
        if area.intersects(fitz.Rect(bounds))
    ]
    if ops != ["fill-image"]:
        return False
    scale = fitz.Matrix(w / sx, 0, 0, h / sy, -x0 * w / sx, -y0 * h / sy)
    pix = page.get_pixmap(
        matrix=scale, clip=fitz.Rect(box), colorspace=fitz.csRGB, alpha=False
    )
    if not fitz.Rect(pix.irect).contains(fitz.Rect(crop)):
        return False
    projected = np.frombuffer(pix.samples_mv, np.uint8).reshape(
        pix.height, pix.width, 3
    )
    return np.array_equal(
        projected[y - pix.y : b - pix.y, x - pix.x : r - pix.x], im[y:b, x:r]
    )


def _regions(page):
    if page.rotation:
        return
    # get_image_info(xrefs=True) may hash every decoded bitmap, even before
    # the per-image size check. Bound the total page budget independently.
    if sum(i["width"] * i["height"] for i in page.get_image_info()) > 32_000_000:
        return
    for info in page.get_image_info(xrefs=True):
        w, h = info["width"], info["height"]
        # Cap work before decoding and bound contour extraction memory.
        if min(w, h) < 42 or w * h > 16_000_000:
            continue
        if not info.get("xref") or info.get("has-mask"):
            continue
        sx, xy, yx, sy, x0, y0 = info["transform"]
        if (
            sx <= 0
            or sy <= 0
            or xy
            or yx
            or not page.rect.intersects(fitz.Rect(info["bbox"]))
        ):
            continue
        if not 0.95 <= (sx / w) / (sy / h) <= 1.05:
            continue
        try:
            pix = fitz.Pixmap(page.parent, info["xref"])
        except (RuntimeError, ValueError):
            continue
        if pix.alpha or not pix.colorspace or (w, h) != (pix.width, pix.height):
            continue
        if pix.colorspace.n != 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        im = np.frombuffer(pix.samples_mv, np.uint8).reshape(h, w, 3)
        # Use the lightest channel to isolate dark rules from colour posters.
        gray = cv2.max(cv2.max(im[:, :, 0], im[:, :, 1]), im[:, :, 2])
        _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        for rect, unit in _candidates(ink):
            crop = _quiet(ink, rect, unit)
            if not crop:
                continue
            x, y, r, b = crop
            box = rounded(
                (x0 + x * sx / w, y0 + y * sy / h, x0 + r * sx / w, y0 + b * sy / h)
            )
            if fitz.Rect(box).is_empty or not page.rect.contains(fitz.Rect(box)):
                continue
            if overlap(page.rect, box) > 0.5:
                # A large code must be isolated. No body ink may lie beyond
                # the code and its white quiet zone on the source bitmap.
                strips = (ink[:y], ink[b:], ink[y:b, :x], ink[y:b, r:])
                if any(s.any() for s in strips):
                    continue
                outer = (im[:y], im[b:], im[y:b, :x], im[y:b, r:])
                if any(s.max() - s.min() > 32 for s in outer):
                    continue
                if overlap(page.rect, info["bbox"]) < 0.95:
                    continue
            if _visible(page, info, box, crop, im):
                yield box, im[y:b, x:r].copy()


def _graphic_label(span, box, isolated):
    if span.get("source") != "ocr" or not inside(span, box):
        return False
    if any(span.get(k) for k in ("expr", "parts", "system", "latex", "lead")):
        return False
    extent = fitz.Rect(span["box"])
    size = fitz.Rect(box)
    fraction = overlap(extent, size)
    # On an isolated symbol all exterior ink has already been ruled out.
    # OCR sometimes reads entire locator rows as low-confidence words.
    if isolated and fraction > 0.5 and span.get("confidence", 1) < 0.7:
        return True
    # Keep central logo labels as graphic evidence. A long reading across
    # the symbol, or any reading crossing the crop, remains in the text path.
    return (
        fraction >= 0.98
        and extent.width <= size.width / 2
        and extent.height <= size.height / 2
    )


def discover(page, spans, layout):
    """Return non-overlapping source QR bounds without mutating OCR evidence."""
    result = []
    for box, _ in _regions(page):
        if any(overlap(box, other) > 0.1 for other in result):
            continue
        if any(
            d["type"] in {"table", "display_formula", "inline_formula"}
            and max(overlap(box, d["box"]), overlap(d["box"], box)) > 0.15
            for d in layout
        ):
            continue
        isolated = overlap(page.rect, box) > 0.5
        if any(
            (
                inside(s, box)
                or max(overlap(s["box"], box), overlap(box, s["box"])) > 0.05
            )
            and not _graphic_label(s, box, isolated)
            for s in spans
        ):
            continue
        result.append(box)
    return result


def verified(page, box):
    """Recheck placement and symbol structure from the PDF at export."""
    return any(candidate == list(box) for candidate, _ in _regions(page))


def picture(page, box):
    """Emit just the validated source pixels, never a full rendered page."""
    for candidate, rgb in _regions(page):
        if candidate == list(box):
            ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if ok:
                return BytesIO(png.tobytes())
    raise ValueError("Source code graphic could not be verified")

"""Preserve isolated freehand source ink crossing a colour stamp.

Not a signature recognizer. A mark must be physically linked to the stamp,
unlike regular printed type, and wholly separable from text. All accepted
pixels come from the local page render. No strokes are drawn or inpainted.
"""

from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .parse import overlap, rounded


def _em(spans):
    sizes = [
        s["size"]
        for s in spans
        if s.get("size", 0) > 0
        and not s.get("vertical")
        and s.get("source") == "ocr"
        and s.get("confidence", 0) >= 0.8
    ]
    return median(sizes) if len(sizes) >= 3 else 0


def _orientation(component, unit):
    # Average non-axial edge energy at a small fraction of one type unit.
    # Isolated horizontal rules and rectangular outlines score near zero.
    pad = max(1, round(unit / 6))
    smooth = cv2.GaussianBlur(
        np.pad(component.astype(np.float32), pad), (0, 0), unit / 25
    )
    dx, dy = [cv2.Sobel(smooth, cv2.CV_32F, 1 - k, k) for k in range(2)]
    mag = cv2.magnitude(dx, dy)
    return float(
        np.sum(mag * np.abs(np.sin(2 * cv2.phase(dx, dy)))) / max(float(mag.sum()), 1)
    )


def _groups(candidates, unit):
    # Link detached strokes of the same writing band, without merging pixels.
    pending = set(candidates)
    while pending:
        cluster = set()
        stack = [pending.pop()]
        while stack:
            a = stack.pop()
            cluster.add(a)
            x, y, w, h = candidates[a]
            for b in list(pending):
                xx, yy, ww, hh = candidates[b]
                gap = max(xx - x - w, x - xx - ww)
                overlap_y = min(y + h, yy + hh) - max(y, yy)
                if (gap <= 1.5 * unit and abs(y + h / 2 - yy - hh / 2) <= unit) or (
                    gap < 0 and overlap_y > unit / 4
                ):
                    pending.remove(b)
                    stack.append(b)
        yield cluster


def _ink_group(labels, stats, unit, contact, bounds):
    candidates = {}
    crossing = set()
    angles = {}
    x0, y0, x1, y1 = bounds
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Multiple sparse connected strokes larger than ordinary type.
        if not (
            1.35 * unit < max(w, h) < 6 * unit
            and min(w, h) > unit / 2
            and 0.04 < area / (w * h) < 0.34
        ):
            continue
        region = np.s_[y : y + h, x : x + w]
        part = labels[region] == k
        angle = _orientation(part, unit)
        if angle < 0.32:
            continue
        candidates[k] = (x, y, w, h)
        angles[k] = angle
        if not np.any(contact[region][part]):
            continue
        yy, xx = np.nonzero(part)
        inside = (x + xx >= x0) & (x + xx < x1) & (y + yy >= y0) & (y + yy < y1)
        if 0.05 < inside.mean() < 0.95 and contact[region][part].mean() > 0.05:
            crossing.add(k)
    if not crossing:
        return
    found = []
    for group in _groups(candidates, unit):
        if len(group) < 2 or group.isdisjoint(crossing):
            continue
        if median(angles[k] for k in group) < 0.52:
            continue
        x, y, w, h = np.asarray([candidates[k] for k in group]).T
        # Reject large headings with a common baseline and repeated square
        # glyphs, and regular rows of digits even when one touches a seal.
        # A larger type size can produce spurious apparent baseline jitter.
        # Use the local height of candidate letters when they form disjoint
        # boxes. Pen strokes can instead weave through each other's x ranges.
        order = np.argsort(x)
        gaps = x[order][1:] - (x + w)[order][:-1]
        interleaved = np.any(gaps < -np.minimum(w[order][1:], w[order][:-1]) / 4)
        pitch = unit if interleaved else max(unit, float(np.median(h)))
        if max(np.ptp(y + h), np.ptp(y)) < pitch / 2:
            continue
        if np.ptp(h) < unit / 2 or np.ptp(w / h) < 0.35:
            continue
        u, v = (x + w).max(), (y + h).max()
        a, b = x.min(), y.min()
        if not (3 * unit <= u - a <= 12 * unit and 1.5 * unit <= v - b <= 6 * unit):
            continue
        if min(a, b, labels.shape[1] - u, labels.shape[0] - v) < unit / 4:
            continue
        found.append((group, (a, b, u, v)))
    if len(found) == 1:
        return found[0]


def _owned(spans, selected, raw, left, top, z, unit):
    """Accept OCR labels only when their ink belongs to the freehand mark."""
    ids = []
    h, w = raw.shape
    for s in spans:
        box = fitz.Rect(s["box"]) * fitz.Matrix(z, z)
        x, y, u, v = box.irect
        x, y, u, v = x - left, y - top, u - left, v - top
        if min(u, v) <= 0 or x >= w or y >= h:
            continue
        region = np.s_[max(y, 0) : v, max(x, 0) : u]
        ink = (selected[region] & raw[region]).sum()
        if not ink:
            continue
        # A printed line running into a signature, a number, a formula or
        # dense OCR evidence must never be subsumed by the graphic.
        text = s["text"]
        if (
            s.get("source") != "ocr"
            or any(
                s.get(k)
                for k in ("expr", "latex", "system", "lead", "vertical", "parts")
            )
            or any(c.isdecimal() for c in text)
            or min(x, y, w - u, h - v) < 0
            or ink < 0.94 * raw[region].sum()
            or (
                (s.get("confidence", 1) >= 0.75 or len(text.strip()) > 1)
                and (
                    box.height < 1.5 * unit
                    or box.width < 1.35 * unit * len(text.strip())
                )
            )
        ):
            return
        ids.append(s["id"])
    return ids


def _select(rgb, mask, box, spans, left, top, z):
    unit = _em(spans) * z
    if unit < 16 or not mask.any():
        return
    gray = rgb.max(axis=2)
    paper = np.percentile(gray, 85)
    cut = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)[0]
    if paper < 180 or cut > 0.85 * paper:
        return
    # Strongly coloured pixels, including the seal itself, are excluded.
    chroma = np.ptp(rgb, axis=2)
    neutral = chroma < (255 - gray) * 1.25
    dark = (gray <= cut) & neutral
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    if n < 3:
        return
    radius = round(unit / 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    contact = cv2.dilate(mask.astype(np.uint8), kernel)
    bounds = [round(a * z - o) for a, o in zip(box, (left, top, left, top))]
    proposal = _ink_group(labels, stats, unit, contact, bounds)
    if not proposal:
        return
    group, (x, y, u, v) = proposal
    # Hysteresis over real dark pixels restores faint connected pen edges.
    # Do not let weak connectivity grow into another text line or the edge
    # of the analysis window. Reject texture and ruling leaks.
    soft = neutral & (gray < ((2 * paper + cut) / 3))
    _, weak = cv2.connectedComponents(soft.astype(np.uint8))
    selected = np.isin(labels, list(group))
    active = np.unique(weak[selected])
    expanded = np.isin(weak, active[active > 0])
    # Include detached marks only inside the same freehand envelope and
    # close to established strokes. Dilation measures proximity only.
    near = cv2.dilate(expanded.astype(np.uint8), kernel)
    for k, (a, b, w, h, area) in enumerate(stats[1:], 1):
        if k in group or a < x or b < y or a + w > u or b + h > v:
            continue
        part = np.s_[b : b + h, a : a + w]
        if area > unit and np.any(near[part][labels[part] == k]):
            selected[part] |= labels[part] == k
    active = np.unique(weak[selected])
    expanded = np.isin(weak, active[active > 0])
    a, b, w, h = cv2.boundingRect(expanded.astype(np.uint8))
    if (
        min(a, b, gray.shape[1] - a - w, gray.shape[0] - b - h) < unit / 4
        or max(x - a, y - b, a + w - u, b + h - v) > unit
        or expanded.sum() > 2.5 * selected.sum()
    ):
        return
    selected = expanded
    ids = _owned(spans, selected, dark, left, top, z, unit)
    if ids is None:
        return
    return selected, ids


def recover_ink(rgb, mask, box, spans, left, top, z):
    """Mask of foreground ink only in a padded render around a source stamp."""
    result = _select(rgb, mask, box, spans, left, top, z)
    return result[0] & ~mask.astype(bool) if result else np.zeros_like(mask, dtype=bool)


def propose_ink(page, box, spans):
    """Return local source extent, transparent PNG and attached OCR IDs."""
    em = _em(spans)
    r = fitz.Rect(box)
    if not em or r.is_empty or not page.rect.contains(r):
        return
    if min(r.width, r.height) < 3 * em or max(r.width, r.height) > 18 * em:
        return
    # A boundary-crossing stroke must finish inside the original scan.
    # The padded crop is an analysis window only, never exported.
    pad = 6 * em
    region = (r + (-pad, -pad, pad, pad)) & page.rect
    if not any(overlap(region, i["bbox"]) > 0.98 for i in page.get_image_info()):
        return
    z = 48 / em
    pix = page.get_pixmap(
        matrix=fitz.Matrix(z, z), clip=region, colorspace=fitz.csRGB, alpha=False
    )
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    x, y, u, v = (r * fitz.Matrix(z, z)).irect
    core = np.s_[y - pix.y : v - pix.y, x - pix.x : u - pix.x]
    chroma = np.ptp(rgb, axis=2)
    stamp = np.zeros_like(chroma, dtype=bool)
    noise, peak = np.percentile(chroma[core], [25, 95])
    if peak < max(10, noise * 3):
        return
    stamp[core] = chroma[core] >= max(peak / 2, noise * 2)
    result = _select(rgb, stamp, box, spans, pix.x, pix.y, z)
    if not result:
        return
    selected, ids = result
    a, b, w, h = cv2.boundingRect(selected.astype(np.uint8))
    clip = rounded(
        [(a + pix.x) / z, (b + pix.y) / z, (a + w + pix.x) / z, (b + h + pix.y) / z]
    )
    if not page.rect.contains(fitz.Rect(clip)) or overlap(page.rect, clip) > 0.1:
        return
    region = np.s_[b : b + h, a : a + w]
    ink = selected[region]
    bgra = np.zeros((h, w, 4), np.uint8)
    bgra[ink, :3] = rgb[region][ink, ::-1]
    bgra[ink, 3] = 255
    ok, png = cv2.imencode(".png", bgra)
    if ok:
        return clip, png.tobytes(), ids

"""Separate explicit PDF appearances without editing the source document."""

import hashlib
import re

import numpy as np
import pymupdf as fitz

from .parse import overlap, rounded

# A deliberately small subset of PDF marked content. Only a standalone,
# balanced graphics-state invocation of one named Form XObject qualifies.
# Do not parse arbitrary strings, inline images, or nested dictionaries.
_NAME = rb"/[A-Za-z0-9_.#-]+"
_NUMBER = rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_MARK = re.compile(
    rb"/Artifact\s*<<(?P<props>(?:\s*" + _NAME + rb"\s*" + _NAME + rb")+\s*)>>\s*BDC\s+"
    rb"q\s+(?:(?:" + _NUMBER + rb"\s+){6}cm\s+)?"
    rb"(?:" + _NAME + rb"\s+gs\s+)?(?P<form>" + _NAME + rb")\s+Do\s+Q\s+EMC\s*\Z"
)

KINDS = {"signature", "watermark"}
# A foreground appearance must leave the underlying document responsible
# for at least half of every output pixel. Darker marks remain behind text.
MAX_FRONT_ALPHA = 255 // 2


def same_appearances(observed, declared):
    """Older IR records contained the image hash but no stacking evidence.

    Permit only an entirely legacy inventory to omit this field. Those
    objects retain their original background-only export behaviour.
    """
    if not any("paint" in layer for layer in declared):
        observed = [
            {k: v for k, v in layer.items() if k != "paint"} for layer in observed
        ]
    return observed == declared


def _record(kind, box, raw, description):
    return dict(
        kind=kind,
        box=rounded(box),
        ids=[],
        alt=description,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _signatures(page, widgets):
    """Keep the actual visible appearance, never the signature value or certificate."""
    layers = []
    blobs = {}
    # PDF widgets are painted in the page's annotation-array order. Never
    # assign an order if the iterator leaves out, or reorders, annotations.
    if [item[0] for item in page.annot_xrefs()] != [w.xref for w in widgets]:
        return
    for order, w in enumerate(widgets, 1):
        if w.field_type != fitz.PDF_WIDGET_TYPE_SIGNATURE or not w.is_signed:
            return
        doc = page.parent
        typ, flag = doc.xref_get_key(w.xref, "F")
        if typ == "int" and int(flag) & (1 | 2 | 32):
            return
        r = w.rect
        if (
            doc.xref_get_key(w.xref, "AP/N")[0] != "xref"
            or r.is_empty
            or overlap(page.rect, r) > 0.25
            or overlap(r, page.rect) < 0.995
        ):
            return
        # Widget._annot exposes the annotation display list in PyMuPDF.
        # Render only the appearance so underlying type is not duplicated.
        z = min(3, 1600 / max(r.width, r.height))
        annotation = w._annot
        pix = annotation.get_pixmap(
            matrix=fitz.Matrix(z, z), alpha=True, colorspace=fitz.csRGB
        )
        if not pix.width or not pix.height or not any(pix.samples[3::4]):
            return
        description = " ".join(annotation.get_text().split())
        if len(description) > 256 or any(ord(c) < 32 for c in description):
            return
        raw = pix.tobytes("png")
        layer = _record("signature", r, raw, description)
        layer["paint"] = {"order": order}
        blobs[layer["sha256"]] = raw
        layers.append(layer)
    return layers, blobs


def _watermark(page):
    # Never discard an unmarked overlay based on slope, colour or repeated text.
    if page.annot_xrefs() or not page.get_images():
        return
    refs = page.get_contents()
    if len(refs) != 1 or page.parent.xref_get_key(refs[0], "Length")[0] != "int":
        return
    if int(page.parent.xref_get_key(refs[0], "Length")[1]) > 65536:
        return
    data = page.read_contents()
    if len(data) > 262144 or b"/Watermark" not in data:
        return
    mark = _MARK.search(data)
    if not mark or not re.search(rb"/Subtype\s*/Watermark(?=[\s/]|$)", mark["props"]):
        return
    if not any(
        not parent and name == mark["form"][1:].decode("ascii")
        for _, name, parent, _ in page.get_xobjects()
    ):
        return
    # Restrict the background to an ordinary scanned image. A complex
    # stream can contain comments, binary data and nested marked content.
    body = data[: mark.start()].strip()
    if not re.fullmatch(
        rb"(?:" + _NAME + rb"\s*<<\s*/MCID\s+\d+\s*>>\s*BDC\s+)?q\s+"
        rb"(?:" + _NUMBER + rb"\s+){6}cm\s+" + _NAME + rb"\s+Do\s+Q(?:\s+EMC)?",
        body,
    ) or body.startswith(b"/") != body.endswith(b"EMC"):
        return
    images = page.get_image_info()
    if len(images) != 1 or overlap(page.rect, images[0]["bbox"]) < 0.6:
        return
    return body, mark[0]


def _set_stream(page, data):
    doc = page.parent
    x = doc.get_new_xref()
    doc.update_object(x, "<<>>")
    doc.update_stream(x, data)
    page.set_contents(x)
    return doc.reload_page(page)


def _composite(original, clean, pix, rect, z):
    """Compare actual PDF pixels with source-over compositing in drawing order.

    MuPDF's alpha pixmap is premultiplied. Its rasterizer and the integer
    source-over sum may differ by two channel levels from 8-bit rounding.
    A different blend mode, invisible mark or mismatched clip must not be
    promoted to the foreground. Do not store a crop of the underlying text.
    """

    def pixels(page):
        rendered = page.get_pixmap(
            matrix=fitz.Matrix(z, z), clip=rect, colorspace=fitz.csRGB, alpha=False
        )
        if rendered.irect != pix.irect:
            raise ValueError("Layer clip differs from the source")
        return np.frombuffer(rendered.samples, np.uint8).reshape(
            pix.height, pix.width, 3
        )

    front = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 4)
    source, base = pixels(original), pixels(clean)
    visible = 0
    # Bound temporary arithmetic arrays independently of page dimensions.
    for start in range(0, pix.height, 128):
        rows = slice(start, start + 128)
        top = front[rows]
        under = base[rows].astype(np.int16)
        result = source[rows].astype(np.int16)
        weight = (255 - top[:, :, 3:]).astype(np.uint16)
        mixed = top[:, :, :3] + ((under.astype(np.uint16) * weight + 127) // 255)
        if np.any(np.abs(mixed.astype(np.int16) - result) > 2):
            return
        visible += int(np.count_nonzero(np.any(np.abs(under - result) > 2, axis=2)))
    if not visible:
        return
    return {"order": 1, "alpha_max": int(front[:, :, 3].max()), "visible": visible}


def _split_mark(original, work, body, mark):
    overlay = _set_stream(work[0], mark)
    ops = overlay.get_bboxlog()
    if not ops or any(op[0] not in {"fill-text", "stroke-text"} for op in ops):
        return
    trace = overlay.get_texttrace()
    if not trace or not all(0 < t["opacity"] < 1 for t in trace):
        return
    description = " ".join(overlay.get_text().split())
    if (
        not description
        or len(description) > 256
        or any(ord(c) < 32 for c in description)
    ):
        return
    rect = fitz.Rect()
    for _, box in ops:
        rect |= fitz.Rect(box)
    rect &= overlay.rect
    if rect.is_empty or overlap(overlay.rect, rect) > 0.45:
        return
    z = min(3, 1800 / max(rect.width, rect.height))
    pix = overlay.get_pixmap(
        matrix=fitz.Matrix(z, z), clip=rect, alpha=True, colorspace=fitz.csRGB
    )
    alpha = np.frombuffer(pix.samples, np.uint8)[3::4]
    if not alpha.size or not alpha.any() or (alpha > 0).mean() > 0.4:
        return
    raw = pix.tobytes("png")
    layer = _record("watermark", rect, raw, description)
    clean = _set_stream(overlay, body)
    if clean.get_text().strip() or len(clean.get_image_info()) != 1:
        return
    paint = _composite(original, clean, pix, rect, z)
    if not paint:
        return
    layer["paint"] = paint
    return clean, [layer], {layer["sha256"]: raw}


class _WorkingPage:
    """Expose source numbering, keeping the one-page PDF's methods bound to page zero."""

    def __init__(self, page, number):
        self._page = page
        self.number = number

    def __getattr__(self, name):
        return getattr(self._page, name)


def separate(page):
    """Return working page, scratch document, declarations and appearance bytes.

    The owner of a temporary page must stay alive for the duration of its use.
    Export replays the same separation from the original and checks hashes.
    """
    empty = page, None, [], {}
    try:
        widgets = list(page.widgets()) if page.annot_xrefs() else []
        if widgets:
            result = _signatures(page, widgets)
            if not result:
                return empty
            layers, blobs = result
        else:
            mark = _watermark(page)
            if not mark:
                return empty
        work = fitz.open()
        work.insert_pdf(
            page.parent, from_page=page.number, to_page=page.number, widgets=False
        )
        if widgets:
            clean = work[0]
            if list(clean.widgets()):
                return empty
        else:
            result = _split_mark(page, work, *mark)
            if not result:
                return empty
            clean, layers, blobs = result
        # Preserve the source page id used by the evidence inventory.
        return _WorkingPage(clean, page.number), work, layers, blobs
    except (
        AttributeError,
        ValueError,
        RuntimeError,
        TypeError,
        IndexError,
        OverflowError,
    ):
        return empty

"""Faithful local foregrounds for scanned stamps sharing space with live text."""

import hashlib
from io import BytesIO

import cv2
import numpy as np
import pymupdf as fitz

from docx.oxml import OxmlElement as XML
from docx.oxml.ns import qn
from docx.shared import Pt

from .parse import overlap, rounded


def _separate(page, box):
    r = fitz.Rect(box)
    # Only a compact region fully backed by an original image can qualify.
    if (
        r.is_empty
        or not page.rect.contains(r)
        or overlap(page.rect, r) > 0.25
        or min(r.width, r.height) < max(r.width, r.height) / 4
        or not any(overlap(r, d["bbox"]) > 0.95 for d in page.get_image_info())
    ):
        return
    z = min(3, 1400 / max(r.width, r.height))
    pix = page.get_pixmap(
        matrix=fitz.Matrix(z, z), clip=r, colorspace=fitz.csRGB, alpha=False
    )
    if min(pix.width, pix.height) < 20:
        return
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    chroma = np.ptp(rgb, axis=2)
    noise, peak = np.percentile(chroma, [25, 95])
    if peak < max(10, noise * 3):
        return
    # Require agreement of the foreground colour direction across the
    # region. No assumptions about ink hue or about the language on a seal.
    vectors = rgb.astype(np.float32) - rgb.mean(2, keepdims=True, dtype=np.float32)
    tint = np.median(vectors[chroma >= peak], axis=0)
    size = np.linalg.norm(tint)
    if size < peak / 2:
        return
    similar = (vectors * (tint / size)).sum(2) > 0.8 * np.linalg.norm(vectors, axis=2)
    if similar[chroma >= peak].mean() < 0.85:
        return
    mask = similar & (chroma >= max(noise * 2, peak / 5, 6))
    if not 0.025 < mask.mean() < 0.58:
        return
    y, x = np.where(mask)
    if (
        np.ptp(x) < 0.6 * pix.width
        or np.ptp(y) < 0.6 * pix.height
        or np.std(x) < pix.width / 7
        or np.std(y) < pix.height / 7
    ):
        return
    # Preserve original foreground RGB exactly. Clear unselected pixels
    # including all channels, so there is no hidden crop of the document.
    bgra = np.zeros((*rgb.shape[:2], 4), np.uint8)
    bgra[mask, :3] = rgb[mask, ::-1]
    bgra[mask, 3] = 255
    ok, png = cv2.imencode(".png", bgra)
    if not ok:
        return
    return png.tobytes(), mask, rgb, pix.x, pix.y, z


def propose_layer(page, box, spans):
    box = rounded(box)
    result = _separate(page, box)
    if not result:
        return
    png, mask, rgb, left, top, z = result
    # Exclude black glyphs even when they lie inside the marked region.
    # Discount long, thin ruling lines in both directions.
    neutral = ((rgb.max(2) < 160) & ~mask).astype(np.uint8)
    for im in (neutral, neutral.T):
        rule = cv2.morphologyEx(
            im, cv2.MORPH_OPEN, np.ones((1, max(2, im.shape[1] // 3)), np.uint8)
        )
        im[rule > 0] = 0
    ids = []
    labels = []
    # Do not charge a larger stamp label for black text that has its own
    # smaller OCR box. Only exclude ink inside a separately retained reading.
    owned = np.zeros_like(neutral)
    for other in spans:
        if not overlap(other["box"], box):
            continue
        r = (fitz.Rect(other["box"]) * fitz.Matrix(z, z)).irect
        ys = slice(max(0, r.y0 - top), max(0, r.y1 - top))
        xs = slice(max(0, r.x0 - left), max(0, r.x1 - left))
        part = neutral[ys, xs]
        if part.size and part.mean() > 0.05 and part.sum() > mask[ys, xs].sum() * 2:
            owned[ys, xs] = 1
    for s in spans:
        if (
            overlap(s["box"], box) < 0.85
            or s.get("expr")
            or s.get("parts")
            or s.get("latex")
            or s.get("lead")
            or s.get("system")
            or s.get("source") != "ocr"
            or s.get("vertical")
        ):
            continue
        r = (fitz.Rect(s["box"]) * fitz.Matrix(z, z)).irect
        ys = slice(max(0, r.y0 - top), max(0, r.y1 - top))
        xs = slice(max(0, r.x0 - left), max(0, r.x1 - left))
        ink = mask[ys, xs]
        if not ink.size or ink.mean() < 0.05:
            continue
        dark = neutral[ys, xs] & (1 - owned[ys, xs])
        if owned[ys, xs].mean() > 0.5:
            continue
        # Mixed or ambiguous labels remain in the ordinary text stream.
        if dark.sum() > 0.12 * ink.sum() or dark.mean() > 0.025:
            continue
        ids.append(s["id"])
        labels.append(s["text"])
    return dict(
        kind="seal",
        box=rounded(box),
        ids=ids,
        alt=" ".join(labels),
        sha256=hashlib.sha256(png).hexdigest(),
        ink_fraction=round(float(mask.mean()), 4),
    )


def _extent(layer):
    x, y, u, v = layer["box"]
    return tuple(int(Pt(k)) for k in (x, y, u - x, v - y))


def _name(layer):
    return (
        {
            "seal": "SourceStamp",
            "watermark": "SourceWatermark",
            "signature": "SourceAppearance",
            "ink": "SourceInk",
        }[layer["kind"]]
        + "-"
        + layer["sha256"]
    )


def _stack(layer, raw):
    """Only a composited, partially transparent watermark can cover live text."""
    from .pdf_layers import MAX_FRONT_ALPHA

    if "paint" not in layer:
        return "1", "0"
    evidence = layer["paint"]
    if not isinstance(evidence, dict):
        raise ValueError("Invalid layer order")
    ordinal = evidence.get("order")
    if type(ordinal) is not int or not 1 <= ordinal < 2**32:
        raise ValueError("Invalid layer order")
    if layer["kind"] == "signature" and set(evidence) == {"order"}:
        return "1", str(ordinal)
    if (
        layer["kind"] != "watermark"
        or ordinal != 1
        or set(evidence) != {"order", "alpha_max", "visible"}
    ):
        raise ValueError("Unexpected foreground image")
    png = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if png is None or png.ndim != 3 or png.shape[2] != 4 or png.dtype != np.uint8:
        raise ValueError("Missing source transparency")
    alpha = png[:, :, 3]
    peak = int(alpha.max())
    visible = evidence["visible"]
    active = int(np.count_nonzero(alpha))
    if (
        peak != evidence["alpha_max"]
        or type(visible) is not int
        or not 0 < visible <= active
        or active > alpha.size * 0.4
    ):
        raise ValueError("Watermark pixels disagree with the source")
    # A mostly invisible overlay does not license a new mark over all
    # reflowed body content. Retain it behind text if support is weak.
    foreground = peak <= MAX_FRONT_ALPHA and visible * 2 >= active
    return ("0" if foreground else "1"), str(ordinal)


def emit_layer(p, src, layer, blobs=None, spans=()):
    if layer["kind"] == "seal":
        result = _separate(src, layer["box"])
        raw = result and result[0]
    elif layer["kind"] == "ink":
        from .scan_ink import propose_ink

        result = propose_ink(src, layer["parent_box"], spans)
        raw = (
            result[1]
            if result and result[0] == layer["box"] and result[2] == layer["ids"]
            else None
        )
    else:
        raw = (blobs or {}).get(layer["sha256"])
    if not raw or hashlib.sha256(raw).hexdigest() != layer["sha256"]:
        raise ValueError("Source layer changed before export")
    behind, height = _stack(layer, raw)
    x, y, w, h = _extent(layer)
    shape = p.add_run().add_picture(BytesIO(raw), width=w, height=h)
    root = shape._inline
    root.tag = qn("wp:anchor")
    for name, value in dict(
        simplePos="0",
        relativeHeight=height,
        behindDoc=behind,
        locked="1",
        layoutInCell="0",
        allowOverlap="1",
        distL="0",
        distR="0",
        distT="0",
        distB="0",
    ).items():
        root.set(name, value)
    pos = XML("wp:simplePos")
    pos.set("x", "0")
    pos.set("y", "0")
    root.insert(0, pos)
    for i, (name, value) in enumerate([("positionH", x), ("positionV", y)], 1):
        axis = XML("wp:" + name)
        axis.set("relativeFrom", "page")
        offset = XML("wp:posOffset")
        offset.text = str(value)
        axis.append(offset)
        root.insert(i, axis)
    info = root.find(qn("wp:docPr"))
    info.set("name", _name(layer))
    info.set("descr", layer["alt"])
    root.insert(root.index(info), XML("wp:wrapNone"))


def _verify_picture(anchor, blip, width, height):
    """A hash alone cannot reveal a cropped, rotated or faded drawing."""

    def children(parent, *tags):
        if [node.tag for node in parent] != [qn(name) for name in tags]:
            raise ValueError("Unexpected layer drawing or effect")
        return tuple(parent)

    _, pos_h, pos_v, _, _, _, _, graphic = children(
        anchor,
        "wp:simplePos",
        "wp:positionH",
        "wp:positionV",
        "wp:extent",
        "wp:wrapNone",
        "wp:docPr",
        "wp:cNvGraphicFramePr",
        "a:graphic",
    )
    for node in (pos_h, pos_v):
        children(node, "wp:posOffset")
    (data,) = children(graphic, "a:graphicData")
    (pic,) = children(data, "pic:pic")
    props, fill, shape = children(pic, "pic:nvPicPr", "pic:blipFill", "pic:spPr")
    name, _ = children(props, "pic:cNvPr", "pic:cNvPicPr")
    img, stretch = children(fill, "a:blip", "a:stretch")
    (rect,) = children(stretch, "a:fillRect")
    transform, geometry = children(shape, "a:xfrm", "a:prstGeom")
    off, ext = children(transform, "a:off", "a:ext")
    if (
        name.get("hidden") is not None
        or img is not blip
        or len(img)
        or rect.attrib
        or transform.attrib
        or (off.get("x"), off.get("y")) != ("0", "0")
        or (ext.get("cx"), ext.get("cy")) != (str(width), str(height))
        or geometry.get("prst") != "rect"
        or len(geometry)
    ):
        raise ValueError("Source picture visibility changed")


def verify_layers(archive, roots, ir):
    """Allow only declared source layers. Reject every other anchor."""
    from lxml import etree as ET
    import posixpath

    expected = []
    for page in ir["pages"]:
        layers = page.get("scan_layers", [])
        ordinal = 0
        for layer in layers:
            if layer.get("kind") in {"watermark", "signature"}:
                ordinal += 1
                if "paint" in layer and (
                    not isinstance(layer["paint"], dict)
                    or layer["paint"].get("order") != ordinal
                ):
                    raise ValueError("Source layer order changed")
            expected.append(layer)
    nodes = [(root, node) for root in roots for node in root.iter(qn("wp:anchor"))]
    if len(expected) != len(nodes):
        raise ValueError("Undeclared floating content")
    if not expected:
        return
    rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
    media = {
        r.get("Id"): r.get("Target")
        for r in rels
        if r.get("Type", "").endswith("/image") and not r.get("TargetMode")
    }
    for layer, (root, anchor) in zip(expected, nodes):
        x, y, w, h = _extent(layer)
        info = anchor.find(qn("wp:docPr"))
        ext = anchor.find(qn("wp:extent"))
        blobs = list(anchor.iter(qn("a:blip")))
        if (
            layer.get("kind") not in {"seal", "watermark", "signature", "ink"}
            or root.tag != qn("w:document")
            or anchor.get("locked") != "1"
            or len(list(anchor.iter(qn("pic:pic")))) != 1
            or anchor.get("simplePos") != "0"
            or anchor.get("layoutInCell") != "0"
            or anchor.get("allowOverlap") != "1"
            or anchor.get("hidden") is not None
            or anchor.find(qn("wp:wrapNone")) is None
            or len(blobs) != 1
            or blobs[0].get(qn("r:link")) is not None
            or info is None
            or info.get("hidden") is not None
            or ext is None
            or info.get("name") != _name(layer)
            or info.get("descr") != layer["alt"]
            or (ext.get("cx"), ext.get("cy")) != (str(w), str(h))
        ):
            raise ValueError("Unexpected source stamp object")
        for axis, val in (("positionH", x), ("positionV", y)):
            node = anchor.find(qn("wp:" + axis))
            if (
                node is None
                or node.get("relativeFrom") != "page"
                or node.findtext(qn("wp:posOffset")) != str(val)
            ):
                raise ValueError("Stamp position changed")
        name = media.get(blobs[0].get(qn("r:embed")), "")
        if not name.startswith("media/") or posixpath.normpath(name) != name:
            raise ValueError("Invalid source image relationship")
        raw = archive.read("word/" + name)
        if hashlib.sha256(raw).hexdigest() != layer["sha256"]:
            raise ValueError("Stamp pixels changed")
        behind, height = _stack(layer, raw)
        if (anchor.get("behindDoc"), anchor.get("relativeHeight")) != (behind, height):
            raise ValueError("Layer visibility or order changed")
        _verify_picture(anchor, blobs[0], w, h)

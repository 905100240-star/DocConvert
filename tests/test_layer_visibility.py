"""Evidence, z-order and visibility of local PDF appearances."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

import cv2
import docx
import numpy as np
import pymupdf as fitz
from docx.oxml.ns import qn
from lxml import etree as ET

from flowdoc.pdf_layers import same_appearances, separate
from flowdoc.scan_layers import emit_layer, verify_layers
from flowdoc.visible_layers import check_visibility


def marked_page(doc, alpha=0.25, blend="Normal", colour="0 0 .8"):
    page = doc.new_page(width=280, height=180)
    field = np.full((180, 280, 3), (190, 220, 215), np.uint8)
    field[:, 150:, 0] = 100
    page.insert_image(page.rect, stream=cv2.imencode(".png", field)[1].tobytes())
    image = page.get_images()[0][7]
    font = page.insert_font(fontname="helv")
    ref = doc.get_new_xref()
    doc.update_object(
        ref,
        f"<</Type/XObject/Subtype/Form/BBox[0 0 140 48]/Resources<</Font<</F {font} 0 R>>>>>>",
    )
    doc.update_stream(ref, f"{colour} rg BT /F 27 Tf 8 10 Td (Review) Tj ET".encode())
    resource = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
    doc.xref_set_key(resource, "XObject/T", f"{ref} 0 R")
    doc.xref_set_key(resource, "ExtGState", f"<</G<</ca {alpha} /BM /{blend}>>>>")
    stream = (
        f"q 280 0 0 180 0 0 cm /{image} Do Q\n"
        "/Artifact <</Subtype /Watermark>> BDC q 1 0 0 1 72 60 cm /G gs /T Do Q EMC"
    )
    doc.update_stream(page.get_contents()[0], stream.encode())
    return doc.reload_page(page)


def package(page, layers, blobs):
    document = docx.Document()
    paragraph = document.add_paragraph("text")
    for layer in layers:
        emit_layer(paragraph, page, layer, blobs)
    buf = BytesIO()
    document.save(buf)
    return buf


class VisibilityTests(TestCase):
    def test_strong_opacity_behind_translucent_above(self):
        for opacity, behind in [(0.2, "0"), (0.4, "0"), (0.85, "1")]:
            with self.subTest(opacity=opacity), fitz.open() as doc:
                page = marked_page(doc, opacity)
                clean, scratch, layers, blobs = separate(page)
                self.assertEqual(len(layers), 1)
                self.assertGreater(layers[0]["paint"]["visible"], 0)
                with ZipFile(package(clean, layers, blobs)) as z:
                    root = ET.fromstring(z.read("word/document.xml"))
                    anchor = next(root.iter(qn("wp:anchor")))
                    self.assertEqual(anchor.get("behindDoc"), behind)
                    verify_layers(z, [root], {"pages": [{"scan_layers": layers}]})
                scratch.close()

    def test_legacy_and_strict_metadata(self):
        with fitz.open() as doc:
            clean, scratch, layers, blobs = separate(marked_page(doc))
            legacy = deepcopy(layers)
            del legacy[0]["paint"]
            self.assertTrue(same_appearances(layers, legacy))
            with ZipFile(package(clean, legacy, blobs)) as z:
                root = ET.fromstring(z.read("word/document.xml"))
                self.assertEqual(next(root.iter(qn("wp:anchor"))).get("behindDoc"), "1")
                verify_layers(z, [root], {"pages": [{"scan_layers": legacy}]})
            legacy[0]["sha256"] = "0" * 64
            self.assertFalse(same_appearances(layers, legacy))
            altered = deepcopy(layers)
            altered[0]["paint"]["alpha_max"] += 1
            self.assertFalse(same_appearances(layers, altered))
            with self.assertRaises(ValueError):
                package(clean, altered, blobs)
            scratch.close()

    def test_rendered_ink_only_counts_effective_paint(self):
        with fitz.open() as source, TemporaryDirectory() as temp:
            clean, scratch, layers, blobs = separate(marked_page(source))
            buf = package(clean, layers, blobs)
            payload = buf.getvalue()
            ir = {
                "pages": [
                    {
                        "width": clean.rect.width,
                        "height": clean.rect.height,
                        "scan_layers": layers,
                    }
                ]
            }
            layer = layers[0]
            path = Path(temp) / "render.pdf"
            for case, expected in [
                ("visible", "visible"),
                ("covered", "obscured"),
                ("wrong_box", "misplaced"),
                ("wrong_page", "misplaced"),
                ("shared", "uncertain"),
                ("flattened", "uncertain"),
            ]:
                with self.subTest(case=case), fitz.open() as render:
                    pg = render.new_page(
                        width=clean.rect.width, height=clean.rect.height
                    )
                    rect = fitz.Rect(layer["box"])
                    if case == "wrong_box":
                        rect += fitz.Rect(15, 20, 15, 20)
                    if case == "wrong_page":
                        pg = render.new_page(
                            width=clean.rect.width, height=clean.rect.height
                        )
                    if case != "flattened":
                        xref = pg.insert_image(
                            rect, stream=blobs[layer["sha256"]], keep_proportion=False
                        )
                    if case == "covered":
                        pg.draw_rect(rect, fill=(1, 1, 1))
                    if case == "shared":
                        pg.insert_image(fitz.Rect(0, 0, 60, 30), xref=xref)
                    original = render.tobytes()
                    path.write_bytes(original)
                    summary = check_visibility(ir, buf, path)
                    self.assertEqual(summary["details"][0]["status"], expected)
                    self.assertEqual(ir["quality"]["layer_visibility"], summary)
                    self.assertEqual(len(ir["issues"]), int(case != "visible"))
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(buf.getvalue(), payload)
                    if case == "covered":
                        self.assertEqual(summary["details"][0]["visible_fraction"], 0)
                    if case == "wrong_page":
                        self.assertEqual(summary["details"][0]["rendered_page"], 2)
            scratch.close()

    def test_absent_render_and_non_watermarks(self):
        ir = {"pages": [{"scan_layers": [{"kind": "signature"}]}]}
        self.assertEqual(check_visibility(ir, None, None)["total"], 0)
        ir["pages"][0]["scan_layers"] = [{"kind": "watermark", "sha256": "0" * 64}]
        res = check_visibility(ir, BytesIO(), None)
        self.assertEqual(res["uncertain"], 1)
        self.assertEqual(res["review_pages"], [1])
        self.assertEqual(ir["issues"][0]["code"], "layer_visibility_review")

    def test_nonstandard_blend_not_promoted(self):
        with fitz.open() as doc:
            page = marked_page(doc, blend="Multiply")
            self.assertEqual(separate(page)[2], [])

    def test_annotation_order_is_preserved_behind_body(self):
        # Isolate XML ordering from PDF signing. These are mock appearance
        # declarations, not digital signatures or certificate assertions.
        with fitz.open() as doc:
            clean, scratch, layers, blobs = separate(marked_page(doc))
            layers = [
                {**layers[0], "kind": "signature", "paint": {"order": order}}
                for order in (1, 2)
            ]
            with ZipFile(package(clean, layers, blobs)) as z:
                root = ET.fromstring(z.read("word/document.xml"))
                order = [
                    (e.get("behindDoc"), e.get("relativeHeight"))
                    for e in root.iter(qn("wp:anchor"))
                ]
                self.assertEqual(order, [("1", "1"), ("1", "2")])
                verify_layers(z, [root], {"pages": [{"scan_layers": layers}]})
                with self.assertRaises(ValueError):
                    verify_layers(z, [root], {"pages": [{"scan_layers": layers[::-1]}]})
                alternate = deepcopy(layers)
                del alternate[1]["paint"]
                self.assertFalse(same_appearances(layers, alternate))
            scratch.close()

    def test_lost_or_hidden_layer_is_rejected(self):
        with fitz.open() as doc:
            clean, scratch, layers, blobs = separate(marked_page(doc))
            with ZipFile(package(clean, layers, blobs)) as z:
                body = ET.fromstring(z.read("word/document.xml"))
                for tag, key, val in [
                    ("wp:anchor", "behindDoc", "1"),
                    ("wp:anchor", "relativeHeight", "3"),
                    ("wp:docPr", "hidden", "1"),
                    ("a:ext", "cy", "1"),
                    ("a:xfrm", "rot", "3600"),
                    ("wp:anchor", "layoutInCell", "1"),
                ]:
                    other = deepcopy(body)
                    next(other.iter(qn(tag))).set(key, val)
                    with self.assertRaises(ValueError):
                        verify_layers(z, [other], {"pages": [{"scan_layers": layers}]})
                ET.SubElement(
                    next(body.iter(qn("a:blip"))), qn("a:alphaModFix"), amt="0"
                )
                with self.assertRaises(ValueError):
                    verify_layers(z, [body], {"pages": [{"scan_layers": layers}]})
            scratch.close()

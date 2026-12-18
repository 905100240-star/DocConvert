"""End-to-end safety checks for separated PDF appearance streams."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import pymupdf as fitz
from lxml import etree as ET
from docx.oxml.ns import qn

from flowdoc.__main__ import convert
from flowdoc.pdf_layers import separate
from flowdoc.native_flow import regular_flow
from flowdoc.parse import get_spans
from flowdoc.plan import plan, para
from flowdoc.write import scan_neighbors


def marked(doc, *, alpha=0.23, tag="Watermark", extra=b""):
    page = doc.new_page(width=320, height=200)
    _, pixels = cv2.imencode(".png", np.full((200, 320, 3), 238, np.uint8))
    page.insert_image(page.rect, stream=pixels.tobytes())
    image = page.get_images()[0][7]
    font = page.insert_font(fontname="helv")
    ref = doc.get_new_xref()
    doc.update_object(
        ref,
        f"<</Type/XObject/Subtype/Form/BBox [0 0 130 40]/Resources<</Font<</Letter {font} 0 R>>>>>>",
    )
    doc.update_stream(ref, b"BT /Letter 22 Tf 4 7 Td (Example) Tj ET")
    resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
    doc.xref_set_key(resources, "XObject/Layer", f"{ref} 0 R")
    doc.xref_set_key(resources, "ExtGState", f"<</Fade<</ca {alpha}>>>>")
    data = (
        f"/Figure << /MCID 7 >> BDC q 320 0 0 200 0 0 cm /{image} Do Q EMC\n"
        f"/Artifact << /Type /Pagination /Subtype /{tag} >> BDC q 1 0 0 1 45 80 cm /Fade gs /Layer Do Q EMC\n"
    ).encode()
    doc.update_stream(page.get_contents()[0], data + extra)
    return doc.reload_page(page)


class LayerTests(TestCase):
    def test_separate_only_declared_and_reproducible_form(self):
        with fitz.open() as doc:
            doc.new_page()
            p = marked(doc)
            original = p.read_contents()
            clean, owner, layers, blobs = separate(p)
            self.assertEqual(len(layers), 1)
            self.assertEqual(layers[0]["alt"], "Example")
            self.assertEqual(clean.number, 1)
            self.assertEqual(len(clean.get_image_info(xrefs=True)), 1)
            self.assertFalse(clean.get_text().strip())
            self.assertEqual(p.read_contents(), original)
            self.assertIn("Example", p.get_text())
            self.assertEqual(separate(p)[2:], (layers, blobs))
            self.assertLess(len(blobs[layers[0]["sha256"]]), 320 * 200)
            owner.close()

    def test_no_heuristic_or_unbalanced_extraction(self):
        for args in [
            dict(tag="Header"),
            dict(alpha=1),
            dict(extra=b" q 0 0 30 20 re f Q"),
        ]:
            with self.subTest(args=args), fitz.open() as pdf:
                pg = marked(pdf, **args)
                self.assertEqual(separate(pg)[2], [])
                self.assertIn("Example", pg.get_text())

    def test_unsigned_fields_stay_in_the_source(self):
        with fitz.open() as pdf:
            pg = pdf.new_page()
            widget = fitz.Widget()
            widget.field_type = fitz.PDF_WIDGET_TYPE_SIGNATURE
            widget.field_name = "Empty signature field"
            widget.rect = fitz.Rect(80, 100, 200, 140)
            pg.add_widget(widget)
            pg = pdf.reload_page(pg)
            self.assertEqual(separate(pg)[2], [])
            self.assertEqual(len(list(pg.widgets())), 1)

    def test_isolated_code_without_ocr_or_layout(self):
        with TemporaryDirectory() as folder, fitz.open() as doc:
            sym = cv2.QRCodeEncoder_create().encode("test graphic")
            im = np.pad(sym, 3, constant_values=255).repeat(5, 0).repeat(5, 1)
            size = im.shape[0]
            pg = doc.new_page(width=size, height=size)
            pg.insert_image(pg.rect, stream=cv2.imencode(".png", im)[1].tobytes())
            path = Path(folder) / "item.pdf"
            doc.save(path)
            with patch(
                "flowdoc.parse.LocalOCR.read",
                side_effect=AssertionError("unexpected OCR"),
            ):
                ir = convert(path, path.with_suffix(".docx"), use_layout=False)
            self.assertEqual(ir["quality"]["figures"], 1)
            self.assertFalse(ir["pages"][0]["source"])
            with ZipFile(path.with_suffix(".docx")) as z:
                root = ET.fromstring(z.read("word/document.xml"))
                self.assertEqual(len(list(root.iter(qn("wp:inline")))), 1)
                self.assertFalse(list(root.iter(qn("wp:anchor"))))


class NativeSpacing(TestCase):
    def test_regular_flow_preserves_plain_text_and_rules(self):
        for z in (0.75, 1.5):
            with self.subTest(scale=z), fitz.open() as doc:
                pg = doc.new_page(width=400 * z, height=440 * z)
                for row in range(9):
                    text = (
                        "Alpha and another line of ordinary text here."
                        if row
                        else "Form"
                    )
                    pg.insert_text((35 * z, (45 + 24 * row) * z), text, fontsize=12 * z)
                pg.draw_line((68 * z, 46 * z), (208 * z, 46 * z), width=0.5 * z)
                spans = get_spans(pg)
                layout = plan(pg, spans, [], False, {}, [])
                original = [x["text"].strip() for x in spans]
                regular_flow(layout, pg)
                self.assertTrue(layout.get("native_flow"))
                blocks = layout["sections"][0]["columns"][0]["blocks"]
                self.assertTrue(
                    any(
                        run.get("field_stop") and run.get("underline")
                        for run in blocks[0]["runs"]
                    )
                )
                self.assertEqual(
                    "".join(
                        "".join(r["text"].split()) for b in blocks for r in b["runs"]
                    ),
                    "".join("".join(x.split()) for x in original),
                )

    def test_disjoint_illustrations_need_real_shared_band(self):
        def row(y):
            return dict(kind="p", size=10, lines=1, box=[12, y, 162, y + 11])

        def fig(x):
            return dict(kind="figure", box=[x, 15, x + 40, 93])

        group = [row(12), fig(182), fig(240), row(39), row(63), row(80)]
        result = list(scan_neighbors(group))
        self.assertEqual(result[0].get("method"), "parallel_drawings")
        self.assertEqual(len(result[0]["rows"][0]), 3)
        group[2] = fig(206)
        self.assertFalse(
            any(
                item.get("method") == "parallel_drawings"
                for item in scan_neighbors(group)
            )
        )

    def test_native_flow_avoids_mixed_layout(self):
        for pg in [
            {"scan": True},
            {"sections": [{"columns": [{}, {}]}]},
            {"sections": [{"columns": [{"blocks": [{"kind": "table"}] * 8}]}]},
        ]:
            regular_flow(pg, None)
            self.assertNotIn("native_flow", pg)

    def test_marker_width_does_not_change_paragraph_alignment(self):
        s = dict(
            id="a",
            source="ocr",
            text="▲",
            y=32,
            size=12,
            box=[142, 20, 158, 33],
            blank_rules=[dict(range=(0, 1), box=[110, 35, 190, 36])],
        )
        b = para([[s]], 300, 0, 12)
        self.assertEqual(b["align"], "center")
        self.assertTrue(all(r.get("underline") for r in b["runs"]))

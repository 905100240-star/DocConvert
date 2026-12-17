import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import docx
import pymupdf as fitz
from docx.oxml.ns import qn

from app import available_path
from flowdoc.__main__ import convert
from flowdoc.parse import digest
from flowdoc.quality import inspect_docx
from flowdoc.write import picture


class Conversion(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.src = self.base / "原始.pdf"
        self.out = self.src.with_suffix(".docx")
        self.pdf = fitz.open()
        self.addCleanup(self.pdf.close)
        self.p = self.pdf.new_page(width=480, height=620)

    def save(self):
        self.pdf.save(self.src)

    def test_native_two_columns(self):
        for i in range(23):
            for x, word in [(28, "Left"), (254, "Right")]:
                self.p.insert_text(
                    (x, 50 + i * 16), f"{word} column line number {i + 1}.", fontsize=11
                )
        self.save()
        ir = convert(
            self.src, self.out, use_layout=False, ir_path=self.base / "local.json"
        )
        self.assertEqual(len(ir["pages"][0]["sections"][0]["columns"]), 2)
        d = docx.Document(self.out)
        text = "".join(p.text for p in d.paragraphs)
        self.assertLess(
            text.index("Left column line number 23"),
            text.index("Right column line number 1"),
        )
        self.assertEqual(text.count("column line number"), 46)
        self.assertEqual(len(d.inline_shapes), 0)
        self.assertEqual(
            json.loads((self.base / "local.json").read_text("utf8"))["sha256"],
            digest(self.src),
        )
        self.assertIn("column", d.element.xml)
        d.paragraphs[0].add_run(" updated")
        d.save(self.out)
        with self.assertRaisesRegex(ValueError, "text counts"):
            inspect_docx(self.out, ir)

    def test_grid_and_merged_cell(self):
        for y in [70, 100, 130, 160]:
            self.p.draw_line((50, y), (350, y))
        for x in [50, 150, 250, 350]:
            self.p.draw_line((x, 100 if x == 150 else 70), (x, 160))
        for r, line in enumerate(
            [["Total", "", "Year"], ["A", "10.50", "2024"], ["B", "15", "2025"]]
        ):
            for c, value in enumerate(line):
                if value:
                    self.p.insert_text((55 + 100 * c, 90 + 30 * r), value)
        self.save()
        ir = convert(self.src, self.out, use_layout=False)
        self.assertEqual(ir["quality"]["source_tables"], 1)
        t = docx.Document(self.out).tables[0]
        self.assertEqual(t.cell(1, 1).text, "10.50")
        self.assertEqual(t.cell(0, 1).text, "Total")
        self.assertIn("gridSpan", t._tbl.xml)

    def test_no_page_crop(self):
        with self.assertRaisesRegex(ValueError, "Full-page"):
            picture(self.p, self.p.rect)

    def test_review_mismatch_and_protected_paths(self):
        self.p.insert_text((40, 80), "Unmodified.")
        self.save()
        original = digest(self.src)
        self.out.write_bytes(b"keep")
        profile = self.base / "bad.json"
        profile.write_text('{"sha256":"wrong"}')
        with self.assertRaisesRegex(ValueError, "different PDF"):
            convert(self.src, self.out, profile)
        for dest in [self.src, self.out]:
            with self.assertRaises(ValueError):
                convert(self.src, self.out, ir_path=dest)
        self.assertEqual(original, digest(self.src))
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertNotEqual(available_path(self.base, self.src.stem, False), self.out)

    def test_equation_review(self):
        self.p.insert_text((70, 90), "12")
        self.save()
        profile = self.base / "eq.json"
        profile.write_text(
            json.dumps(
                dict(
                    sha256=digest(self.src),
                    defaults=dict(equations=[[[45, 65, 120, 105], "[1/2]"]]),
                )
            )
        )
        ir = convert(self.src, self.out, profile)
        self.assertEqual(ir["quality"]["math"], 1)
        self.assertEqual(len(list(docx.Document(self.out).element.iter(qn("m:f")))), 1)
        self.assertEqual(ir["quality"]["checked_source_chars"], 2)

    def test_rotation_and_blank(self):
        self.p.insert_text((60, 150), "source")
        self.p.set_rotation(90)
        self.pdf.new_page()
        self.save()
        ir = convert(self.src, self.out, use_layout=False)
        self.assertGreater(ir["pages"][0]["width"], ir["pages"][0]["height"])
        self.assertEqual(len(ir["pages"]), 2)
        self.assertEqual(ir["quality"]["text_chars"], 6)

    def test_real_offline_ocr_and_layout(self):
        with fitz.open() as drawing:
            src = drawing.new_page(width=480, height=620)
            for i in range(6):
                src.insert_text(
                    (34, 90 + 64 * i), f"Offline receipt 2026 item {i + 1}", fontsize=26
                )
            pix = src.get_pixmap(matrix=fitz.Matrix(2, 2))
        self.p.insert_image(self.p.rect, pixmap=pix)
        self.save()
        with (
            patch(
                "socket.socket.connect", side_effect=AssertionError("Network forbidden")
            ) as conn,
            patch("socket.getaddrinfo", side_effect=AssertionError("No DNS")) as dns,
        ):
            ir = convert(self.src, self.out)
        conn.assert_not_called()
        dns.assert_not_called()
        self.assertTrue(ir["pages"][0]["scan"])
        self.assertTrue(ir["pages"][0]["layout"])
        self.assertEqual(ir["quality"]["figures"], 0)
        self.assertIn(
            "2026", "".join(p.text for p in docx.Document(self.out).paragraphs)
        )
        self.assertEqual(ir["quality"]["textboxes"], 0)


if __name__ == "__main__":
    unittest.main()

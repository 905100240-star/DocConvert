import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import docx
import pymupdf as fitz

from flowdoc.__main__ import convert
from flowdoc.scan import add_fractions, retry_lines


class Regions(unittest.TestCase):
    def setUp(self):
        pdf = fitz.open()
        self.addCleanup(pdf.close)
        self.pdf = pdf
        self.page = pdf.new_page(width=500, height=700)

    def test_long_low_confidence_line(self):
        span = dict(text="?", box=[30, 48, 290, 62], confidence=0.47)
        with patch("flowdoc.scan.line", return_value=("recovered original line", 0.97)):
            retry_lines(self.page, None, [span])
        self.assertEqual(span["initial"], ["?", 0.47])
        self.assertEqual(span["text"], "recovered original line")

    def test_fraction_requires_rule_and_two_confident_digits(self):
        layout = [dict(type="inline_formula", score=0.98, box=[125, 80, 140, 105])]
        a = dict(text="left", box=[90, 87, 123, 99], y=97)
        b = dict(text="right", box=[142, 87, 176, 99], y=97)
        items = [a, b]
        issues = []
        add_fractions(self.page, layout, None, items, issues)
        self.assertEqual(items, [a, b])
        self.page.draw_line((127, 92), (138, 92), width=0.55)
        with patch("flowdoc.scan.line", side_effect=[["3", 0.99], ["8", 0.5]]):
            add_fractions(self.page, layout, None, items, issues)
        self.assertEqual(items, [a, b])
        with patch("flowdoc.scan.line", side_effect=[["3", 0.99], ["8", 0.96]]):
            add_fractions(self.page, layout, None, items, issues)
        self.assertEqual(items[-1]["expr"], "[3/8]")
        self.assertEqual(issues[-1]["code"], "fraction_review")

    def test_header_is_not_carried_to_next_page(self):
        self.page.insert_text((20, 32), "Confidential")
        self.page.insert_text((45, 100), "Page one")
        self.pdf.new_page(width=500, height=700).insert_text((45, 100), "Page two")
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "source.pdf"
            out = pdf.with_suffix(".docx")
            self.pdf.save(pdf)
            with patch("flowdoc.__main__.Layout") as detector:
                detector.return_value.detect.side_effect = [
                    [dict(type="header", score=0.97, box=[10, 10, 110, 40])],
                    [],
                ]
                convert(pdf, out)
            result = docx.Document(out)
            self.assertEqual(
                result.sections[0].header.paragraphs[0].text, "Confidential"
            )
            self.assertEqual(result.sections[1].header.paragraphs[0].text, "")
            self.assertNotIn("Confidential", "".join(p.text for p in result.paragraphs))


if __name__ == "__main__":
    unittest.main()

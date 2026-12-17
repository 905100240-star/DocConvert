"""Structure checks independent of the development PDFs and their reviewed versions."""

import unittest
from unittest.mock import Mock, patch

import docx
import numpy as np
import pymupdf as fitz
from docx.oxml.ns import qn

from flowdoc.answers import label
from flowdoc.math_scan import confirm_plain, infer_expr
from flowdoc.plan import para
from flowdoc.rescan import signed_decimals
from flowdoc.scan_regions import bind_choices, missed_diagrams, numeric_axes
from flowdoc.write import equation


def span(name, text, box):
    return dict(id=name, text=text, box=box, size=10, y=box[3] - 1, source="ocr")


class ScanRegions(unittest.TestCase):
    def setUp(self):
        self.pdf = fitz.open()
        self.addCleanup(self.pdf.close)
        self.page = self.pdf.new_page(width=400, height=500)
        self.image = np.full((30, 170, 3), 255, dtype=np.uint8)

    def test_underlined_answer_inside_equation(self):
        p = docx.Document().add_paragraph()
        equation(p, "2×(▲)①+[1/2]", 10)
        low = p._p.find(".//" + qn("m:limLow"))
        self.assertEqual(low.find(".//" + qn("m:pos")).get(qn("m:val")), "bot")
        self.assertIn("▲", "".join(low.find(".//" + qn("m:bar")).itertext()))
        self.assertEqual("".join(low.find(qn("m:lim")).itertext()), "①")
        self.assertEqual(len(list(p._p.iter(qn("m:f")))), 1)

    def test_strong_disagreement_on_circled_label(self):
        models = Mock()
        models.recognize.side_effect = [("②", 0.999)] * 4 + [("1", 0.99)] * 3
        self.assertIsNone(label(self.page, models, 65, 120, 43))

    def test_plain_equation_requires_agreement(self):
        models = Mock()
        models.recognize.side_effect = [("(2)88×12.5", 0.99), ("(2)88×12.8", 0.99)]
        self.assertIsNone(confirm_plain(models, self.image, "(2)88×12.5"))
        models.recognize.side_effect = [("(2)88×12.5", 0.99)] * 2
        self.assertEqual(
            confirm_plain(models, self.image, "(2)88x12.5")["expr"], "(2)88×12.5"
        )

    def test_two_votes_cannot_drop_printed_decimal(self):
        models = Mock()
        models.formula.side_effect = [(r"4 2 \div 7", 0.99)] * 2 + [
            (r"4 . 2 \div 7", 0.97)
        ] * 2
        self.assertEqual(infer_expr(models, self.image, "4.2÷7")["expr"], "4.2÷7")
        self.assertEqual(models.formula.call_count, 4)

    def test_disagreement_preserves_signed_integer(self):
        models = Mock()
        models.recognize.return_value = ("-1.5", 0.995)
        models.formula.return_value = ("-15", 0.999)
        s = span("t", "请标出：-15", [10, 30, 100, 40])
        issues = []
        signed_decimals(self.page, [s], models, issues)
        self.assertEqual(s["text"], "请标出：-15")
        self.assertEqual(issues, [])
        models.formula.return_value = ("-1.5", 0.999)
        signed_decimals(self.page, [s], models, issues)
        self.assertEqual(s["text"], "请标出：-1.5")
        self.assertEqual(s["initial"][0]["text"], "请标出：-15")

    def test_missing_option_is_never_filled_from_sequence(self):
        figures = [
            dict(kind="figure", ids=[], box=[50 + i * 80, 20, 100 + i * 80, 70])
            for i in range(3)
        ]
        spans = [span("a", "A.", [36, 45, 47, 55]), span("c", "C.", [196, 45, 207, 55])]
        claimed = set()
        with patch("flowdoc.scan_regions.read_label", return_value=None) as read:
            bind_choices(self.page, spans, figures, claimed, Mock(), [])
            read.assert_called_once()
        self.assertEqual(claimed, {"a", "c"})
        self.assertNotIn("choice", figures[1])
        self.assertEqual(len(spans), 2)

    def test_number_line_requires_tick_alignment_and_no_table(self):
        self.page.draw_line((25, 80), (235, 80), width=0.8)
        for x in range(40, 221, 30):
            self.page.draw_line((x, 75), (x, 80), width=0.8)
        spans = [span("a", "0", [67, 81, 73, 90]), span("b", "1", [97, 81, 103, 90])]
        boxes = list(numeric_axes(self.page, spans, [], 10))
        self.assertEqual(len(boxes), 1)
        self.assertEqual(list(numeric_axes(self.page, spans, boxes, 10)), [])
        spans[0]["box"] = [80, 81, 86, 90]
        self.assertEqual(list(numeric_axes(self.page, spans, [], 10)), [])

    def test_faint_diagram_requires_geometric_evidence(self):
        box = [40, 100, 240, 200]
        layout = [dict(type="image", score=0.52, box=box)]
        labels = [
            span("a", "北", [210, 115, 220, 125]),
            span("b", "校门", [110, 156, 130, 166]),
        ]
        self.assertFalse(list(missed_diagrams(self.page, layout, labels, [])))
        self.page.draw_rect(box, width=1)
        self.assertEqual(len(list(missed_diagrams(self.page, layout, labels, []))), 1)
        self.assertFalse(list(missed_diagrams(self.page, layout, labels, [box])))
        labels.append(span("t", "请把下列内容填写完整。", [50, 120, 165, 132]))
        self.assertFalse(list(missed_diagrams(self.page, layout, labels, [])))

    def test_tall_inline_fraction_does_not_create_heading(self):
        text = dict(span("s", "面积相当于", [40, 60, 90, 80]), size=18)
        frac = dict(span("f", "12", [92, 60, 102, 80]), expr="[1/2]", method="inline")
        p = para([[text, frac]], 230, 40, 10)
        self.assertEqual((p["role"], p["size"]), ("body", 10))

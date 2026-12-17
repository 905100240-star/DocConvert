"""Regression checks for independent scan evidence and editable reflow."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pymupdf as fitz

from flowdoc.algebra_regions import agreed_powers
from flowdoc.detector6 import agrees, detect, supplement
from flowdoc.fraction_check import check_fractions
from flowdoc.math_scan import normalize_latex
from flowdoc.mixed_detect import corroborate
from flowdoc.parse import paper_scan
from flowdoc.plan import para
from flowdoc.quality import math_symbols
from flowdoc.wrap import adjust, fit_wraps


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.doc = fitz.open()
        self.addCleanup(self.doc.close)
        self.page = self.doc.new_page(width=200, height=303)
        self.region = fitz.Rect(22, 61, 112, 72)
        self.models = Mock()
        self.models.recognize.return_value = ("补充说明", 0.99)

    def test_detection_tensor(self):
        def run(name, *, x):
            self.assertEqual(name, "det6/inference.onnx")
            self.assertEqual(x.shape, (1, 3, 128, 96))
            self.assertEqual(x.dtype, np.float32)
            return np.zeros((1, 1, 128, 96), np.float32)

        self.models.run.side_effect = run
        self.assertEqual(detect(self.page, self.models, side=128), [])
        self.models.run.assert_called_once()

    def test_only_new_region_once(self):
        spans, issues = [], []
        supplement(
            self.page, spans, [], self.models, issues, [self.region, self.region]
        )
        self.assertEqual([s["text"] for s in spans], ["补充说明"])
        self.assertEqual(self.models.recognize.call_count, 2)
        self.assertEqual(issues[0]["code"], "recovered_line")

    def test_protected_regions_and_small_existing_text(self):
        for role in ("table", "image", "seal", "display_formula", "inline_formula"):
            layout = [dict(type=role, score=0.95, box=list(self.region))]
            supplement(self.page, [], layout, self.models, [], [self.region])
        spans = [dict(text="甲", box=[26, 63, 31, 71])]
        supplement(self.page, spans, [], self.models, [], [self.region])
        self.models.recognize.assert_not_called()

    def test_conflicting_digits_are_reported(self):
        spans, issues = [], []
        self.models.recognize.side_effect = [("附表共3页", 0.99), ("附表共8页", 0.98)]
        supplement(self.page, spans, [], self.models, issues, [self.region])
        self.assertFalse(spans)
        self.assertEqual(issues[0]["code"], "coverage_uncertain")

    def test_empty_primary_needs_verified_fallback(self):
        ocr = Mock()
        ocr.read.return_value = []

        def rescue(items):
            supplement(
                self.page, items, [], self.models, [], [self.region], rescue=True
            )

        found = paper_scan(self.page, self.page.rect, ocr, [], rescue)
        self.assertEqual(found[0]["text"], "补充说明")
        self.models.recognize.return_value = ("图例", 0.5)
        with self.assertRaisesRegex(ValueError, "No OCR text"):
            paper_scan(self.page, self.page.rect, ocr, [], rescue)

    def test_recovery_gate(self):
        self.assertFalse(agrees([("图例", 0.94)] * 2, False))
        self.assertTrue(agrees([("图例", 0.94)] * 2, True))
        self.assertFalse(agrees([("图例", 0.91)] * 2, True))
        self.assertFalse(agrees([("条件为x=1", 0.99)] * 2, False))

    def test_text_after_inline_mark_stays_editable(self):
        attrs = dict(y=70, size=10, source="ocr")
        label = dict(
            attrs,
            id="1:a",
            text="说明",
            box=[22, 61, 52, 72],
            method="form_symbols",
            parts=[dict(text="说明"), dict(text="", icon=[44, 62, 51, 69])],
        )
        tail = dict(attrs, id="1:b", text="继续", box=[52, 61, 72, 72])
        runs = para([[label, tail]], 155, 22, 10)["runs"]
        self.assertEqual([s["text"] for s in runs], ["说明", "", "继续"])
        self.assertTrue(runs[1]["icon"])
        self.assertFalse(runs[2].get("icon"))


class FormulaTests(unittest.TestCase):
    def match(self, stroke, den="3", expr="[2x-1/3]"):
        models = Mock()
        models.recognize.side_effect = [("2x+1", 0.99), (den, 0.99), ("2x+1", 0.99)]
        s = dict(source="ocr", expr=expr, text=math_symbols(expr), box=[8, 20, 42, 44])
        issues = []
        boxes = [fitz.Rect(10, 20, 39, 30), fitz.Rect(20, 35, 29, 44)]
        with (
            fitz.open() as pdf,
            patch("flowdoc.fraction_check.plus_stroke", return_value=stroke),
        ):
            check_fractions(pdf.new_page(), [s], boxes, models, issues)
        return s, issues

    def test_verified_fraction_sign(self):
        s, issues = self.match(True)
        self.assertEqual(s["text"], "2x+13")
        self.assertEqual(s["expr"], "[2x+1/3]")
        self.assertEqual(s["sign_checks"][0]["original"], "[2x-1/3]")
        self.assertEqual(issues[0]["code"], "verified_math")

    def test_ambiguous_sign_preserves_original(self):
        s, issues = self.match(False)
        self.assertEqual(s["expr"], "[2x-1/3]")
        self.assertEqual(issues[0]["code"], "math_uncertain")
        self.assertEqual(self.match(True, den="8")[0]["expr"], "[2x-1/3]")
        repeated = "[2x-1/3]+[2x-1/3]"
        self.assertEqual(self.match(True, expr=repeated)[0]["expr"], repeated)

    def test_bound_variables_and_values(self):
        raw = "(2)若bs=3,b=4，求b2s+3t的值"
        given, goal = "b^{s}=3,b^{t}=4", "b^{2s+3t}"
        self.assertTrue(agreed_powers(given, goal, raw, raw))
        self.assertFalse(agreed_powers(given, goal, raw, raw.replace("=4", "=5")))
        self.assertFalse(agreed_powers(given.replace("{t}", "{r}"), goal, raw, raw))
        self.assertFalse(agreed_powers(given, goal.replace("+", "-"), raw, raw))

    def test_fraction_needs_stack_and_matching_digits(self):
        self.assertTrue(corroborate("u=[1/3]", "u=", "u=1", True))
        self.assertFalse(corroborate("u=[1/3]", "u=", "u=1", False))
        self.assertFalse(corroborate("u=[1/3]", "u=8", "u=1", True))

    def test_signed_power_bounded_grammar(self):
        for value in ("x^{-2}", "b^{2m-3n+p}", "a^{x+y}"):
            self.assertEqual(normalize_latex(value, signed_powers=True), value)
        for bad in (
            "x^{-}",
            "c^{m-{n+p}}",
            "b^{2m-3n+p+q+s}",
            r"\begin{array}{l}{a^2\\b^2}\end{array}",
        ):
            self.assertIsNone(normalize_latex(bad, signed_powers=True))


class ReflowTests(unittest.TestCase):
    def test_tracking_bound_and_direction(self):
        text = "中文段落" * 10
        self.assertEqual(adjust(text, [14], [16], 10), 1.1)
        self.assertEqual(adjust(text, [16], [14], 10), -0.45)
        for actual in ([], [14], [16, 24], [30], [5]):
            self.assertEqual(adjust(text, [14], actual, 10), 0)

    def test_reject_better_wrap_that_spills(self):
        paragraph = dict(
            kind="p",
            size=10,
            line_lengths=[14, 7],
            box=[0, 0, 140, 24],
            line_boxes=[[0, 0, 140, 12], [0, 12, 70, 24]],
        )
        ir = dict(
            pages=[
                dict(
                    aligned=True,
                    scale=[1],
                    sections=[dict(columns=[dict(blocks=[paragraph])])],
                )
            ]
        )

        def observed(split):
            return {(0, 0): (paragraph, "字" * 21, [14], [split])}

        best = dict(pages=1, matched_anchors=1, spill=[])
        history = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("flowdoc.wrap.fitz.open"),
            patch("flowdoc.wrap.observe", side_effect=[observed(16), observed(14)]),
            patch("flowdoc.wrap.scan_errors", return_value={1: (0, 0)}),
            patch("flowdoc.wrap.compile_doc"),
            patch("flowdoc.wrap.inspect_docx"),
            patch(
                "flowdoc.wrap.render",
                return_value=dict(pages=2, matched_anchors=1, spill=[1]),
            ),
        ):
            path = Path(tmp) / "original.docx"
            selected, result = fit_wraps(
                None, ir, path, path, best, history, None, "word"
            )
        self.assertEqual(selected, path)
        self.assertIs(result, best)
        self.assertNotIn("tracking", paragraph)
        self.assertFalse(history[-1]["accepted"])
        self.assertEqual(history[-1]["after"], 0)

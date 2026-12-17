"""Exercise invariants, independent of any PDF, font or answer file."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pymupdf as fitz

from flowdoc.algebra_regions import agreed_powers
from flowdoc.fraction_rows import check_context, series
from flowdoc.math_scan import infer_expr, recover_math
from flowdoc.mixed_detect import corroborate, decode
from flowdoc.mixed_powers import paired_clauses
from flowdoc.plan import para
from flowdoc.scan_details import option_panels
from flowdoc.worked_math import decode_row, rec_line, recover_worked


class FormulaEvidence(unittest.TestCase):
    def setUp(self):
        self.m = Mock()
        self.img = np.full((24, 128, 3), 255, np.uint8)

    def test_case_currency_and_percent(self):
        for t in ("X+7=19", "z+9=50", "A-7=19"):
            self.m.formula.return_value = (t, 0.99)
            self.assertEqual(infer_expr(self.m, self.img, t)["expr"], t)
            self.assertIsNone(infer_expr(self.m, self.img, t.swapcase()))
        for t in ("18x=2", "18×=2"):
            self.m.formula.return_value = (t, 0.99)
            self.assertIsNone(infer_expr(self.m, self.img, "18%=2"))

    def test_greek_letter_not_transcribed_as_latin(self):
        self.m.recognize.return_value = ("α+8=9", 0.99)
        with patch("flowdoc.worked_math.raster", return_value=self.img):
            self.assertEqual(rec_line(None, None, self.m)[0], "α+8=9")
        self.m.formula.return_value = ("a+8=9", 0.99)
        self.assertIsNone(decode_row(self.m, self.img, "α+8=9", 0.99, "", ""))

    def test_high_confidence_digits_never_waived_by_prefix(self):
        for digit in "02379":
            s = dict(text=digit + "6", confidence=0.99)
            part = dict(
                hit=[s],
                size=10,
                rows=[[1]],
                labels=[],
                lead="",
                label="(4)",
                trail="",
                box=[0, 0, 100, 10],
            )
            spans = [s]
            issues = []
            with (
                patch("flowdoc.worked_math.regions", return_value=[[part]]),
                patch(
                    "flowdoc.worked_math.read_expression",
                    return_value=("[x/5]≥6", 0.99),
                ),
            ):
                recover_worked(SimpleNamespace(number=0), [], spans, self.m, issues)
            self.assertEqual(spans, [s])
            self.assertEqual(issues[0]["code"], "exercise_conflict")

    def test_approximate_sign_cannot_override_number_conflict(self):
        s = dict(
            text="=123+56", confidence=0.995, size=10, source="ocr", box=[0, 0, 90, 12]
        )
        with (
            patch(
                "flowdoc.math_scan.display_boxes", return_value=[fitz.Rect(s["box"])]
            ),
            patch("flowdoc.math_scan.supplementary_rows", return_value=[]),
            patch("flowdoc.math_scan.split_row", return_value=[(s["box"], self.img)]),
            patch(
                "flowdoc.math_scan.infer_expr",
                return_value=dict(expr="123+57=", votes=3),
            ),
            patch("flowdoc.math_scan.confirm_plain", return_value=None),
            patch("flowdoc.math_scan.check_end_sign", return_value="123+57≈"),
        ):
            issues = []
            self.assertFalse(
                recover_math(SimpleNamespace(number=3), [], [s], self.m, issues)
            )
            self.assertEqual(issues[0]["code"], "math_conflict")

    def test_conflicting_operators_are_distinct_decodes(self):
        with patch(
            "flowdoc.mixed_detect.contrast_read",
            return_value=[
                dict(score=0.99, expr="y^{3}÷4"),
                dict(score=0.99, expr="y^{3}+4"),
            ],
        ):
            self.assertIsNone(decode(None, self.m, None, [], "y³÷4", "y³÷4"))
        self.assertFalse(corroborate("8^{u}·9^{v}", "8*·9*", "8u·9", False))

    def test_clause_extraction_preserves_connectors_and_explicit_variables(self):
        t = "(6)条件为a=3,b=4，代入a+b的结果。"
        self.assertEqual("".join(paired_clauses(t)), t)
        self.assertIsNone(paired_clauses("Annual report"))
        wrong = "(7)取qt=9,qv=2，求q2u+v的值"
        self.assertFalse(agreed_powers("q^{u}=9,q^{v}=2", "q^{2u+v}", wrong, wrong))

    def test_letter_is_not_blank(self):
        for ch in ("A", "J", "δ"):
            s = dict(source="ocr", text=f"({ch})")
            check_context(None, s, self.m)
            self.assertEqual(s["text"], f"({ch})")
        self.m.recognize.assert_not_called()

    def test_fraction_list_keeps_observed_separators(self):
        row = fitz.Rect(0, 0, 40, 20)
        page = SimpleNamespace(number=0, rect=fitz.Rect(0, 0, 70, 35))
        mask = np.full((70, 40, 3), 255, np.uint8)
        mask[58:62, 15:18] = 0
        bars = [[0, 0, 10, 20], [15, 0, 25, 20], [30, 0, 40, 20]]
        for char in ("、", ",", "，", ""):
            spans = [dict(source="ocr", text=char.join("111"), box=list(row))]
            with (
                patch("flowdoc.fraction_rows.raster", return_value=mask),
                patch(
                    "flowdoc.fraction_rows.infer_expr",
                    return_value=dict(expr="[1/7]", votes=3, confidence=0.99),
                ),
            ):
                result = series(page, row, spans, self.m, 10, 0, lambda *_: bars)
            if char:
                self.assertEqual(result["expr"], char.join(["[1/7]"] * 3))
            else:
                self.assertIsNone(result)

    def test_panels_need_repeated_anchors_and_consecutive_labels(self):
        for labels, valid in [
            ("EF", True),
            ("αβγ", True),
            ("FJ", False),
            ("AA", False),
        ]:
            spans = []
            for i, ch in enumerate(labels):
                x = 75 * i
                for j in range(4):
                    y = 13 * j
                    spans.append(
                        dict(
                            id=f"1:{i}.{j}",
                            text=ch + ".题" if j == 0 else str(j),
                            source="ocr",
                            box=[x, y, x + 42, y + 10],
                            y=y + 9,
                            size=10,
                            vertical=False,
                            bold=False,
                        )
                    )
            claimed = set()
            option_panels(
                [dict(box=[0, 0, 450, 200], score=1, type="text")],
                spans,
                claimed,
                [],
                [],
                10,
                para,
            )
            self.assertEqual(len(claimed), len(spans) if valid else 0)

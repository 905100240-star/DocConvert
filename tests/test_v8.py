"""Validation of automatic VL fallback. No weights or scanned files required."""

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import pymupdf as fitz

from flowdoc.vl_math import (
    ScanAdvisor,
    align_partners,
    division_candidate,
    line_parts,
    line_proof,
    panel_proof,
    sign_candidate,
    system_read,
)

TWO = r"(1) \left\{\begin{array}{l} 3x \geq y+5 \\ \frac{x+2}{3} -1 < 2-x \end{array}\right."
ROWS = ["3x≥y+5", "[x+2/3]-1<2-x"]


def equation():
    old = ["3x≥y+5", "[x+2/3]-1≤2-x"]
    return dict(
        id="item",
        source="ocr",
        box=[10, 10, 150, 50],
        size=10,
        initial=[dict(text="-1<2-x", confidence=0.95, box=[100, 33, 150, 45])],
        method="worked_math",
        system=old,
        expr="(1)" + "".join(old),
        text="(1)3x≥y+5x+23-1≤2-x",
    )


def line(n):
    return dict(
        id=str(n),
        text="(1)x²÷x",
        box=[20, n * 20, 110, 10 + n * 20],
        source="ocr",
        size=10,
        confidence=0.94,
    )


class AdvisorTest(unittest.TestCase):
    def test_numerator_parentheses_are_not_dropped(self):
        text = TWO.replace("{x+2}", "{(x+2)}")
        parsed = system_read(text, "(1)")
        self.assertEqual(parsed[0][-1], "[(x+2)/3]-1<2-x")
        self.assertIsNone(system_read(text.replace("{(x+2)}", "{(x+2)(x-2)}"), "(1)"))

    def test_restore_label_and_division_only_with_matching_evidence(self):
        body = "(x^{2}-x)÷x"
        s = dict(
            id="m",
            source="ocr",
            box=[45, 20, 160, 35],
            size=10,
            initial=[dict(box=[20, 20, 160, 35], text="(2)(x²-x)÷x")],
            expr="(x^{2}-x)+x.",
            text="(x2-x)+x.",
            verification=dict(
                candidates=[
                    dict(view="dark", score=0.99, scale=z, expr=body) for z in [4, 5]
                ],
                ocr=[("(x²-x)÷x", 0.92)] * 2,
            ),
        )
        self.assertEqual(division_candidate(s)[:2], ("(2)", body))
        self.assertIsNone(division_candidate(dict(s, expr="(x^{3}-x)+x.")))
        weak = deepcopy(s)
        weak["verification"]["ocr"][1] = ("(x²-x)+x", 0.98)
        self.assertIsNone(division_candidate(weak))
        adv = ScanAdvisor()
        adv.model = Mock(init_s=0)
        adv.model.read.return_value = dict(text=r"\[(x^{2}-x)\div x.\]", complete=True)
        ocr = Mock()
        ocr.recognize.return_value = ("(3)", 0.99)
        with patch("flowdoc.vl_math.divided", return_value=[[1, 2, 3, 4]]):
            adv.apply(self.page, [s], [], ocr, Mock(), [])
            adv.model.read.assert_not_called()
            ocr.recognize.return_value = ("(2)", 0.99)
            adv.apply(self.page, [s], [], ocr, Mock(), [])
        self.assertEqual(s["expr"], "(2)" + body + ".")
        self.assertEqual(s["initial"][0]["expr"], "(x^{2}-x)+x.")
        self.assertEqual(s["box"][0], 20)

    def setUp(self):
        pdf = fitz.open()
        self.addCleanup(pdf.close)
        self.page = pdf.new_page()
        self.pdf = pdf

    def test_two_rows_only_and_preserve_relation(self):
        self.assertEqual(system_read(TWO, "(1)"), (ROWS, ""))
        self.assertEqual(system_read(TWO.replace("geq ", "ge "), "(1)"), (ROWS, ""))
        for invalid in (
            TWO.replace("(1)", "(2)"),
            TWO.replace(r"\left\{", ""),
            TWO.replace("2-x", r"2-x\\x+1=5"),
            TWO + " trailing",
            TWO.replace("2-x", r"\input{2-x}"),
            TWO.replace("2-x", "2-"),
        ):
            self.assertIsNone(system_read(invalid, "(1)"), invalid)

    def test_panel_proof_disagreement_and_protected_source(self):
        part = dict(label="(1)", trail="")
        hit = [dict(text="（1）")]
        self.assertEqual(panel_proof(part, hit, TWO, (TWO, 0.94)), (ROWS, ""))
        for bad in (
            TWO.replace("{3}", "{5}"),
            TWO.replace("<", "≤"),
            TWO.replace("2-x", "2+x"),
        ):
            self.assertIsNone(panel_proof(part, hit, TWO, (bad, 0.98)))
        self.assertIsNone(panel_proof(part, hit, TWO, (TWO, 0.79)))
        self.assertIsNone(panel_proof(part, [dict(text="(2)")], TWO, (TWO, 0.95)))
        hit.append(dict(text="x=8", confidence=0.99))
        self.assertIsNone(panel_proof(part, hit, TWO, (TWO, 0.95)))

    def test_require_same_row_and_independent_support(self):
        s = equation()
        self.assertEqual(sign_candidate(s), ("(1)", ROWS))
        for field, value in [
            ("confidence", 0.81),
            ("box", [100, 15, 150, 28]),
            ("text", "-1≤2-x"),
        ]:
            trial = deepcopy(s)
            trial["initial"][0][field] = value
            self.assertIsNone(sign_candidate(trial))
        self.assertIsNone(sign_candidate(dict(s, system=None)))
        self.assertIsNone(sign_candidate(dict(s, trail="备注")))

    def test_sign_requires_two_whole_matching_systems(self):
        for answer in (TWO, TWO.replace("{3}", "{4}"), TWO.replace("<", "≤")):
            s = equation()
            original = deepcopy(s)
            adv = ScanAdvisor()
            adv.model = Mock(init_s=0)
            adv.model.read.return_value = dict(text=answer, complete=True)
            uni = Mock()
            uni.read.return_value = (TWO, 0.93)
            adv.apply(self.page, [s], [], Mock(), uni, [])
            if answer == TWO:
                self.assertEqual(s["system"], ROWS)
                self.assertEqual(s["math_evidence"][0]["previous"], original["system"])
                self.assertEqual(adv.summary()["accepted"], 1)
            else:
                self.assertEqual(s, original)
                self.assertEqual(adv.summary()["accepted"], 0)

    def test_division_requires_dots_and_repeated_ocr(self):
        b = fitz.Rect(line(1)["box"])
        parts = line_parts(r"(1)x^2 \div x")
        model = Mock()
        model.recognize.return_value = ("(1)x²÷x", 0.97)

        def proof():
            return line_proof(self.page, b, line(1)["text"], parts, model, [])

        self.assertIsNone(proof())  # blank page
        with patch("flowdoc.vl_math.divided", return_value=[[1, 2, 3, 4]]):
            self.assertTrue(proof())
            model.recognize.return_value = ("(1)x2÷x", 0.98)
            self.assertIsNone(proof())
            model.recognize.side_effect = [("(1)x²÷x", 0.98)] * 3 + [("(1)x²-x", 0.97)]
            self.assertIsNone(proof())

    def test_caps_truncated_reads_and_reuses_model(self):
        spans = [line(n) for n in range(1, 6)]
        before = deepcopy(spans)
        issues = []
        with patch("flowdoc.vl_math.LocalVL") as runtime:
            runtime.return_value.read.return_value = dict(
                text="(1)x²÷x", complete=False
            )
            adv = ScanAdvisor()
            adv.apply(self.page, spans, [], Mock(), Mock(), issues)
            self.assertEqual(len(adv.logs), 4)
            self.assertEqual([i["reason"] for i in issues], ["vl_incomplete"] * 4)
            adv.apply(self.page, spans, [], Mock(), Mock(), issues)
            runtime.assert_called_once()
            self.assertEqual(len(adv.logs), 8)
        self.assertEqual(spans, before)

    def test_failed_session_keeps_ocr_and_stops_retrying(self):
        spans = [line(1), line(2)]
        issues = []
        with patch(
            "flowdoc.vl_math.LocalVL", side_effect=ValueError("missing")
        ) as runtime:
            adv = ScanAdvisor()
            for _ in range(2):
                adv.apply(self.page, spans, [], Mock(), Mock(), issues)
            runtime.assert_called_once()
        self.assertEqual(spans, [line(1), line(2)])
        self.assertEqual(issues[0]["reason"], "vl_unavailable")
        self.assertTrue(adv.summary()["failed"])

    def test_no_vl_in_table_or_on_native_text(self):
        adv = ScanAdvisor()
        with patch("flowdoc.vl_math.LocalVL") as runtime:
            adv.apply(
                self.page,
                [line(1), dict(line(3), source="native")],
                [dict(type="table", score=0.97, box=[0, 10, 150, 40])],
                Mock(),
                Mock(),
                [],
            )
            runtime.assert_not_called()
        self.assertEqual(adv.summary()["calls"], 0)

    def test_pair_only_adjacent_math_on_same_baseline(self):
        a = equation()
        a["math_evidence"] = [dict(model="paddle_vl")]
        b = dict(equation(), text="(2)x+y=5", box=[180, 10, 260, 50])
        for other in [
            dict(b, text="(4)x+y=5"),
            dict(b, expr=None),
            dict(b, box=[180, 40, 260, 80]),
        ]:
            align_partners([a, other])
            self.assertNotIn("exercise_row", a)
        align_partners([a, b])
        self.assertEqual(a["exercise_row"], b["exercise_row"])

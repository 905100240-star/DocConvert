"""Regression tests for automatic coverage, semantic flow and evidence checks."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf as fitz
from docx import Document

from flowdoc.blanks import recover_blank
from flowdoc.coverage import audit_page, uncovered
from flowdoc.math_scan import normalize_latex
from flowdoc.quality import inspect_docx
from flowdoc.scan_alignment import text_units
from flowdoc.semantic import labels_after_figure, paragraphs
from flowdoc.verify_math import (
    corroborated,
    detached_exponents,
    expressions,
    prose_tokens,
)
from flowdoc.write import emit


def readings(expr):
    return [dict(view=name, expr=expr, score=0.99) for name in ("dark", "dark", "rgb")]


def line(text, x, y, end, k):
    return dict(
        kind="p",
        role="body",
        size=10,
        box=[x, y, end, y + 10],
        lines=1,
        runs=[dict(text=text)],
        align="left",
        ids=[k],
    )


class VerificationTests(unittest.TestCase):
    def test_preserve_styled_fraction_numerator(self):
        self.assertEqual(
            normalize_latex(
                r"\frac { \mathbf { m } + n } { 2 } + \frac { m - n } { 3 } = 1"
            ),
            "[m+n/2]+[m-n/3]=1",
        )
        self.assertIsNone(normalize_latex(r"\frac{\unknown{a}}{2}"))

    def test_minus_changes_only_with_a_second_source(self):
        s = dict(expr="(2)a^{2}-4b-c^{2}")
        alt = "(2)a^{2}-4b+c^{2}"
        self.assertIsNone(corroborated(s, readings(alt), []))
        self.assertEqual(corroborated(s, readings(alt), [("(2)a²-4b+c²", 0.9)]), alt)
        self.assertIsNone(corroborated(s, readings(alt), [("(2)a²-5b+c²", 0.99)]))
        self.assertIsNone(corroborated(s, readings(alt)[1:], [("(2)a²-4b+c²", 1.0)]))

    def test_exponents_require_matching_labels_and_all_operands(self):
        alt = "(3)b^{5}+c^{5}"
        self.assertEqual(corroborated(dict(text="(3)b*+c*."), readings(alt), []), alt)
        self.assertIsNone(corroborated(dict(text="(3)c*+b*"), readings(alt), []))
        self.assertIsNone(corroborated(dict(text="(3)b*+c*"), readings(alt)[:2], []))

    def test_keep_prose_punctuation(self):
        self.assertEqual(
            expressions("（2）若p+q=10，pq=-3，求和。"),
            ("（2）若", "p+q=10,pq=-3", "，求和。"),
        )
        self.assertEqual(expressions("(1)(p−q)³的值；"), ("", "(1)(p-q)^{3}", "的值；"))
        self.assertIsNone(expressions("（3）已知合同编号为A=18，编号B=19。"))
        self.assertIsNone(expressions("3. 面积20m²。"))

    def test_unknown_separator_stays_unknown(self):
        from flowdoc.verify_math import verify_expressions

        mark = dict(
            expr="x+2..4", source="ocr", method="worked_math", box=[2, 1, 40, 12]
        )
        issues = []
        verify_expressions(Mock(number=1), [mark], [], None, issues)
        self.assertEqual(mark["expr"], "x+2..4")
        self.assertEqual(issues[0]["reason"], "ambiguous_separator")

    def test_keep_chinese_connectors_between_equations(self):
        result = prose_tokens("（3）若(u+v)²=9，uv=-3，求u²+v²与(u-v)²的值。")
        self.assertEqual(
            [p["expr"] for p in result if "expr" in p],
            ["(u+v)^{2}=9,uv=-3", "u^{2}+v^{2}", "(u-v)^{2}"],
        )
        self.assertEqual(
            "".join(p["text"] for p in result if "expr" not in p), "（3）若，求与的值。"
        )
        for t in [
            "(2)求面积24m²。",
            "(2)若ASD=20",
            "(2)求(a+b²的值",
            "(1)求a²++b²",
            "(3)若a=3..2",
        ]:
            self.assertIsNone(prose_tokens(t))

    def test_signed_powers_are_opt_in(self):
        self.assertIsNone(normalize_latex("8^{4x-3}"))
        self.assertEqual(normalize_latex("8^{4x-3}", signed_powers=True), "8^{4x-3}")
        for t in ["8^{4x--3}", "8^{4x-}", "8^{4x+{7-8}}"]:
            self.assertIsNone(normalize_latex(t, signed_powers=True))

    def test_reject_disagreement_on_signed_power(self):
        with (
            fitz.open() as doc,
            patch(
                "flowdoc.verify_math.contrast_read",
                return_value=readings("(3)12^{4a+2b}"),
            ),
        ):
            p = doc.new_page()
            p.insert_text((10, 30), "(3) 124a+2b", fontsize=12)
            for digit in ["2", "7"]:
                model = Mock()
                model.recognize.return_value = (f"(3)124a+{digit}b", 0.99)
                s = dict(source="ocr", text="(3)124a+2b", box=[9, 17, 100, 34])
                detached_exponents(p, [s], [], model, [])
                self.assertEqual("expr" in s, digit == "2")


class ContentTests(unittest.TestCase):
    def test_one_paragraph_keeps_all_ids(self):
        blocks = [
            line("4.活动中准备了一批新的计算", 20, 40, 196, "a"),
            line("机，放在教室里。", 30, 53, 135, "b"),
            line("A.选择第一项", 30, 66, 130, "c"),
        ]
        paragraphs(blocks, 20, 180, 10, text_units)
        self.assertEqual(len(blocks), 2)
        b = blocks[0]
        self.assertEqual(b["ids"], ["a", "b"])
        self.assertEqual(b["continuation"], 10)
        d = Document()
        emit(d, None, b, 180, 1, 1, 0)
        self.assertIn("计算机", d.paragraphs[0].text)
        self.assertFalse(d.paragraphs[0]._p.xpath(".//w:br"))
        self.assertAlmostEqual(
            d.paragraphs[0].paragraph_format.first_line_indent.pt, -10
        )

    def test_do_not_merge_neighboring_questions_or_options(self):
        for text in ["2.下一题", "C.两次都一样", "③另一个结论", "（3）看图"]:
            b = [
                line("1.下面哪种方法更合适", 20, 30, 195, 1),
                line(text, 30, 44, 198, 2),
            ]
            paragraphs(b, 20, 180, 10, text_units)
            self.assertEqual(len(b), 2)

    def test_image_mask_keeps_neighboring_prose_out(self):
        pic = dict(
            kind="figure",
            box=[11, 10, 115, 87],
            ids=list(range(4)),
            clip_parts=[[22, 10, 115, 86]],
        )
        lookup = {
            i: dict(id=i, text=t, confidence=0.98, box=[x, y, x + 24, y + 10])
            for i, (x, y, t) in enumerate(
                [(11, 65, "长度"), (12, 76, "25cm"), (86, 65, "宽度"), (86, 76, "32cm")]
            )
        }
        # A wide empty margin on the right can mean labels inside a figure.
        internal = [dict(pic, box=[11, 10, 135, 87])]
        labels_after_figure(internal, lookup, 10)
        self.assertEqual(len(internal), 1)
        cell = [pic]
        labels_after_figure(cell, lookup, 10)
        self.assertEqual(len(cell), 3)
        self.assertGreaterEqual(min(r[0] for r in pic["clip_parts"]), 22)
        self.assertEqual(sorted(s for b in cell for s in b["ids"]), [0, 1, 2, 3])
        self.assertEqual(cell[1]["ids"], [0, 2])

    def test_unaccounted_line_requires_two_readings(self):
        r = fitz.Rect(25, 60, 128, 73)
        for other, count in [("未识出的标题文字", 1), ("另外一段", 0)]:
            with (
                fitz.open() as doc,
                patch("flowdoc.coverage.uncovered", return_value=[r]),
            ):
                p = doc.new_page()
                spans = []
                model = Mock()
                model.recognize.side_effect = [
                    ("未识出的标题文字", 0.99),
                    (other, 0.98),
                ]
                audit_page(p, spans, [], model, [])
                self.assertEqual(len(spans), count)

    def test_drawing_and_recognized_regions_excluded(self):
        with fitz.open() as doc:
            p = doc.new_page()
            p.insert_text((55, 65), "Missing region on this line", fontsize=12)
            area = [45, 44, 255, 80]
            self.assertTrue(list(uncovered(p, [], [])))
            self.assertFalse(
                list(uncovered(p, [], [dict(type="table", score=0.9, box=area)]))
            )
            self.assertFalse(list(uncovered(p, [dict(text="existing", box=area)], [])))

    def test_blank_numerator_needs_geometry(self):
        with fitz.open() as doc:
            p = doc.new_page()
            self.assertIsNone(
                recover_blank(
                    p,
                    fitz.Rect(4, 35, 200, 63),
                    dict(box=[20, 51, 30, 61], text="3"),
                    None,
                )
            )

    def test_missing_source_after_grouping_is_rejected(self):
        ir = dict(
            pages=[
                dict(
                    number=1,
                    sections=[],
                    aligned=True,
                    source=[dict(id="s", text="遗漏")],
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "lost or duplicated"):
            inspect_docx(Path("unused.docx"), ir)

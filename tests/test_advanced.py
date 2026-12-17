"""Model-free tests for the automatic scan and native reconstruction passes."""

import unittest
from unittest.mock import Mock, patch

import cv2
import docx
import numpy as np
import pymupdf as fitz
from docx.oxml.ns import qn

from flowdoc.markers import triangle
from flowdoc.mixed_powers import recover_powers
from flowdoc.native_inline import restore_inline
from flowdoc.plan import para
from flowdoc.scan_details import option_panels
from flowdoc.scan_math_regions import stacks
from flowdoc.scan_style import bind_body, form_lines, tint
from flowdoc.worked_math import number_and_body, reconcile
from flowdoc.write import equation
from tools.scan_benchmark import read_math


def span(i, text, x, y, w=33):
    return dict(
        id=f"1:{i}",
        box=[x, y - 9, x + w, y + 1],
        text=text,
        source="ocr",
        size=10,
        y=y,
        vertical=False,
    )


class AdvancedTest(unittest.TestCase):
    def test_broken_brace_requires_two_unique_labels(self):
        r = fitz.Rect
        boxes = [
            r(5, 15, 7, 25),
            r(9, 16, 12, 24),
            r(15, 15, 17, 25),
            r(20, 17, 22, 24),
        ]
        for y in (9, 23):
            boxes.extend([r(x, y, x + 3, y + 8) for x in (23, 28, 34)])
            boxes.append(r(40, y, 48, y + 8))
        models = Mock()
        models.recognize.return_value = ("(4)", 0.99)
        with (
            fitz.open() as f,
            patch("flowdoc.worked_math.components", return_value=boxes),
        ):
            p = f.new_page()
            with patch("flowdoc.worked_math.ring", side_effect=["①", "①"]):
                self.assertIsNone(number_and_body(p, p.rect, models))
            with patch("flowdoc.worked_math.ring", side_effect=["①", "②"]):
                part = number_and_body(p, p.rect, models)
                self.assertEqual(part["labels"], ["①", "②"])
                self.assertTrue(all(len(row) == 3 for row in part["rows"]))

    def test_do_not_absorb_unrelated_symbols_between_conditions(self):
        items = [
            span(1, "(1)设x=1,y=-", 5, 25, 72),
            span(2, "7", 79, 25, 4),
            span(3, "，求x+y的值", 85, 25, 60),
        ]
        with fitz.open() as f, patch("flowdoc.mixed_powers.condition_pair") as recover:
            recover_powers(f.new_page(), items, None, [])
            recover.assert_not_called()
            self.assertEqual(len(items), 3)

    def test_mixed_runs_keep_chinese_prose(self):
        s = span(1, "若x=2，求x3", 5, 32, 100)
        s.update(
            method="mixed_powers",
            parts=[
                dict(text="若"),
                dict(text="x=2", expr="x=2"),
                dict(text="，求"),
                dict(text="x3", expr="x^{3}"),
            ],
        )
        runs = para([[s]], 130, 5, 10)["runs"]
        self.assertEqual("".join(v["text"] for v in runs), s["text"])
        self.assertEqual([v.get("expr") for v in runs], [None, "x=2", None, "x^{3}"])

    def test_system_structure(self):
        p = docx.Document().add_paragraph()
        equation(p, "(3)x+y=5x-y=[1/2]", 11, ["x+y=5", "x-y=[1/2]"])
        d = p._p.find(".//" + qn("m:d"))
        self.assertEqual(d.find(".//" + qn("m:begChr")).get(qn("m:val")), "{")
        self.assertEqual(d.find(".//" + qn("m:endChr")).get(qn("m:val")), "")
        arr = d.find(".//" + qn("m:eqArr"))
        self.assertEqual([read_math(r) for r in arr], ["x+y=5", "x-y=[1/2]"])
        with self.assertRaises(ValueError):
            equation(p, "x=y", 12, ["x=y", "y=3"])

    def test_signs(self):
        self.assertEqual(reconcile("[3x-1/2]<x-1", "3x-1<x+1"), "[3x-1/2]<x+1")
        self.assertEqual(reconcile("x^{2}-2", "x²÷2"), "x^{2}÷2")
        self.assertEqual(reconcile("2x+8", "2x-3"), "2x+8")

    def test_inline_native(self):
        layout = [dict(box=[0, 0, 50, 40], type="inline_formula", score=0.9)]
        a, b, c = [
            dict(span(i, t, x, y, 5), source="pdf", size=size)
            for i, (t, x, y, size) in enumerate(
                [("x", 3, 18, 11), ("i", 10, 21, 7), ("p", 11, 14, 7)]
            )
        ]
        items = [a, b, c]
        restore_inline(layout, items, {a["id"]}, [])
        self.assertEqual(len(items), 3)
        restore_inline(layout, items, set(), [])
        self.assertEqual(items[0]["expr"], "x_{i}^{p}")
        self.assertEqual(len(items), 1)

    def test_options_keep_order(self):
        layout = [dict(box=[0, 0, 300, 60], type="text", score=0.8)]
        items = [
            span(i, letter + ".题", 10 + i * 70, 12) for i, letter in enumerate("ABCD")
        ]
        for j in range(2):
            items.extend(
                span((j + 1) * 4 + i, str(i) + str(j), 10 + i * 70, 25 + 13 * j)
                for i in range(4)
            )
        objects, claimed = [], set()
        option_panels(layout, items, claimed, objects, [], 10, para)
        self.assertEqual(len(claimed), 12)
        self.assertEqual(
            objects[0]["ids"][:6], ["1:0", "1:4", "1:8", "1:1", "1:5", "1:9"]
        )

    def test_triangle_not_block(self):
        mask = np.zeros((36, 40), np.uint8)
        cv2.fillConvexPoly(mask, np.array([[19, 0], [4, 35], [35, 35]]), 1)
        self.assertTrue(triangle(mask))
        self.assertFalse(triangle(mask[::-1]))
        self.assertFalse(triangle(np.ones_like(mask)))

    def test_stack_requires_two_sides(self):
        r = fitz.Rect(0, 0, 12, 24)
        parts = [
            fitz.Rect(3, 1, 10, 10),
            fitz.Rect(1, 11, 12, 12),
            fitz.Rect(3, 14, 9, 23),
        ]
        self.assertFalse(stacks(parts[:2], r))
        self.assertEqual(stacks(parts, r), [fitz.Rect(1, 1, 12, 23)])

    def test_fields(self):
        s = [span(1, "部门：", 0, 12), span(2, "姓名：", 80, 12)]
        b = para([s], 200, 0, 10)
        with (
            fitz.open() as pdf,
            patch(
                "flowdoc.scan_style.components",
                return_value=[fitz.Rect(34, 12, 74, 13), fitz.Rect(114, 12, 154, 13)],
            ),
        ):
            form_lines(pdf.new_page(), b, {v["id"]: v for v in s})
        self.assertEqual(sum(r.get("underline", False) for r in b["runs"]), 2)

    def test_red_fringes(self):
        b = para([[span(0, "一二三四五六七八", 0, 10, 80)]], 100, 0, 10)
        rgb = np.full((30, 180, 3), 255, np.uint8)
        rgb[:, ::5, 1:] = 0
        with patch("flowdoc.scan_style.raster", return_value=rgb):
            tint(None, b)
        self.assertFalse(b["runs"][0].get("color"))

    def test_flow_text(self):
        layout = [dict(box=[0, 0, 300, 180], type="text", score=0.8)]
        s = [
            span(i, "长行中文段落测试内容" * 2, 40, 15 + i * 18, 200) for i in range(8)
        ]
        blocks = [para([[v]], 200, 40, 10) for v in s]
        bind_body(blocks, {v["id"]: v for v in s}, layout, 280)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0]["ids"]), 8)
        self.assertEqual(blocks[0]["runs"][0]["text"], "".join(v["text"] for v in s))

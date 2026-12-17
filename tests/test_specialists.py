"""CPU-only integration checks. No reference documents or review profiles required."""

import unittest
from unittest.mock import patch

import pymupdf as fitz

from flowdoc.cell_model import model_tables, reread_cell, topology
from flowdoc.inference import Specialists, raster
from flowdoc.math_scan import normalize_latex, recover_math
from flowdoc.rescan import choose_line


class SpecialistsTest(unittest.TestCase):
    def test_missing_value_is_different_from_an_empty_cell(self):
        with fitz.open() as document:
            p = document.new_page()
            box = [15, 15, 150, 35]
            p.draw_rect(box, width=0.5)
            self.assertIsNone(reread_cell(p, None, box, []))
            p.draw_line((24, 25), (28, 25), width=0.35)
            self.assertEqual(reread_cell(p, None, box, [])["text"], "-")
            self.assertIsNone(reread_cell(p, None, box, [dict(source="ocr", text="9")]))

    def test_keep_number_outside_compound_expression(self):
        from flowdoc.inline import compound

        with fitz.open() as document:
            p = document.new_page()
            region = fitz.Rect(40, 40, 140, 60)
            items = [
                dict(
                    id="q",
                    source="ocr",
                    text="(1)25x",
                    box=[25, 43, 63, 57],
                    confidence=0.85,
                )
            ]
            with patch(
                "flowdoc.inline.infer_expr",
                return_value=dict(expr="25×[5/8]÷[7/4]", confidence=0.995, votes=2),
            ):
                self.assertIsNotNone(compound(p, region, items, None, 9, 0))
            self.assertEqual([s["text"] for s in items], ["(1)", "25×58÷74"])

    def test_safe_equations(self):
        self.assertEqual(
            normalize_latex(r"1 2 \div \frac { \pi } { 2 } + x ^ 2"), "12÷[π/2]+x^{2}"
        )
        self.assertEqual(
            normalize_latex(r"\frac { \boldsymbol {2} } {5} \times 25\% ="),
            "[2/5]×25%=",
        )
        for expr in (
            r"\input{file}1+2",
            r"\sqrt{7}",
            r"2+[3",
            r"1+\unknown{5}",
            r"\frac {1} {2",
            r"99",
            r"a=b",
        ):
            self.assertIsNone(normalize_latex(expr), expr)

    def test_table_requires_exact_cover(self):
        rects = [[0, 0, 60, 15], [0, 15, 20, 30], [20, 15, 40, 30], [40, 15, 60, 30]]
        xs, ys, cells = topology(rects)
        self.assertEqual(cells[0], (0, 0, 1, 3))
        self.assertIsNone(topology(rects + rects[:1]))
        self.assertIsNone(topology(rects + [[0, 30, 20, 45]]))

    def test_recognition_protects_numbers(self):
        original = dict(text="上周收入12.6元", confidence=0.85)
        self.assertFalse(choose_line(original, "本周收入12.8元", 0.995))
        self.assertTrue(choose_line(original, "上周收入为12.6元", 0.995))

    def test_cross_model_conflict_retains_ocr(self):
        with fitz.open() as pdf:
            p = pdf.new_page()
            p.insert_text((60, 283), "12+23=", fontsize=15)
            layout = [dict(type="display_formula", score=1.0, box=[59, 270, 115, 286])]
            span = dict(
                text="12+23=",
                box=[61, 272, 110, 284],
                source="ocr",
                size=12,
                confidence=0.99,
            )
            spans = [span]
            issues = []
            with patch(
                "flowdoc.math_scan.infer_expr",
                return_value=dict(expr="12+28=", votes=2),
            ):
                self.assertEqual([], recover_math(p, layout, spans, None, issues))
            self.assertEqual(spans, [span])
            self.assertEqual(issues[0]["code"], "math_conflict")

    def test_both_cell_models_and_formula_run_offline(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network I/O")):
            models = Specialists()
            for wired in (False, True):
                pdf = fitz.open()
                p = pdf.new_page(width=480, height=350)
                spans = []
                for i, row in enumerate(
                    [
                        ["Name", "March", "April", "May"],
                        ["East", "125", "310", "425"],
                        ["West", "227", "310", "356"],
                        ["South", "113", "117", "152"],
                        ["North", "341", "308", "329"],
                    ]
                ):
                    for j, val in enumerate(row):
                        x = 60 + 96 * j
                        y = 60 + 35 * i
                        p.insert_text((x, y), val, fontsize=12)
                        spans.append(
                            dict(
                                id=str((i, j)),
                                text=val,
                                y=y,
                                size=12,
                                source="ocr",
                                confidence=0.999,
                                box=[x, y - 12, x + len(val) * 7, y + 2],
                            )
                        )
                if wired:
                    for i in range(6):
                        p.draw_line((45, 38 + 35 * i), (429, 38 + 35 * i), width=0.65)
                    for j in range(5):
                        p.draw_line((45 + j * 96, 38), (45 + j * 96, 213), width=0.65)
                box = [45, 38, 429, 213] if wired else [57, 48, 389, 204]
                original = [s["text"] for s in spans]
                tabs = []
                model_tables(
                    p,
                    [dict(type="table", box=box, score=1.0)],
                    spans,
                    tabs,
                    [],
                    models,
                    [],
                )
                self.assertEqual(len(tabs), 1)
                self.assertEqual(tabs[0]["model"], "wired" if wired else "wireless")
                self.assertEqual([c["text"] for c in tabs[0]["cells"]], original)
            p.insert_text((60, 283), "12+23=", fontsize=15)
            layout = [dict(type="display_formula", score=1.0, box=[59, 270, 115, 286])]
            edits = recover_math(p, layout, spans, models, [])
            self.assertEqual([e["expr"] for e in edits], ["12+23="])
            self.assertGreater(models.calls["mfr/decoder_model.onnx"], 0)
            self.assertEqual(models.recognize(raster(p, [58, 48, 93, 63]))[0], "Name")

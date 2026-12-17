"""Content, grid and readback invariants using only synthetic observations."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import docx
import numpy as np
import pymupdf as fitz

from flowdoc.algebra_regions import agreed_powers
from flowdoc.cell_model import reread_cell
from flowdoc.evidence import checkpoint, corroborable_change, observe, preserves_values
from flowdoc.math_scan import infer_expr
from flowdoc.parse import detect_tables
from flowdoc.plan import marginal_track, vertical_tracks
from flowdoc.quality import inspect_docx
from flowdoc.rescan import choose_line, scan_columns, signed_decimals
from flowdoc.table_grid import disjoint_grid, internal_columns


class EvidenceTests(unittest.TestCase):
    def test_prose_does_not_change_amounts_symbols_or_variable_case(self):
        for a, b in [
            ("-123.45", "123.45"),
            ("7,25", "725"),
            ("15%", "15"),
            ("€7", "$7"),
            ("X1", "x1"),
            ("α4", "a4"),
            ("10²", "102"),
            ("Q₃", "Q3"),
            ("2㎡", "2m2"),
            ("(300)", "300"),
            ("2×3", "2+3"),
            ("−9", "+9"),
            ("−8+2", "8−2"),
        ]:
            with self.subTest(a=a, b=b):
                self.assertFalse(preserves_values(a, b))
                self.assertFalse(
                    choose_line(
                        dict(text="累计数额为" + a, confidence=0.84),
                        "累计数额为" + b,
                        0.999,
                    )
                )
        self.assertTrue(preserves_values("合计−3.14%", "共计-3.14％"))
        self.assertTrue(
            choose_line(
                dict(text="最新报吿净值为15%", confidence=0.85),
                "最新报告净值为15%",
                0.999,
            )
        )

    def test_independent_printed_strokes_for_relation(self):
        for factor in (0.6, 1, 2):
            for count in (1, 2):
                with fitz.open() as src:
                    p = src.new_page(width=200 * factor, height=100 * factor)
                    for i in range(count):
                        p.draw_line(
                            (91 * factor, (24 + 2 * i) * factor),
                            (99 * factor, (24 + 2 * i) * factor),
                            width=0.75 * factor,
                        )
                    original = dict(
                        text="参考表达式 A3:",
                        confidence=0.88,
                        box=[v * factor for v in (10, 20, 100, 30)],
                    )
                    self.assertEqual(
                        choose_line(original, "参考表达式 A3=", 0.998, page=p),
                        count == 2,
                    )
                    self.assertFalse(
                        choose_line(original, "参考表达式 A8=", 0.998, page=p)
                    )

    def test_signed_crops_are_not_tied_to_prompt_vocabulary(self):
        with fitz.open() as src:
            p = src.new_page()
            models = Mock()
            models.recognize.return_value = ("-42.09", 0.998)
            models.formula.return_value = ("-42.09", 0.998)
            for prefix in ("Value ", "变化量：", "Δ = "):
                s = dict(text=prefix + "-4209", box=[0, 0, 165, 12], source="ocr")
                signed_decimals(p, [s], models, [])
                self.assertEqual(s["text"], prefix + "-42.09")
            s = dict(text="model-4209", box=[0, 0, 165, 12], source="ocr")
            signed_decimals(p, [s], models, [])
            self.assertEqual(s["text"], "model-4209")

    def test_raw_evidence_detached_from_mutations(self):
        source = [dict(id="a", box=[0, 0, 30, 12], text="raw", source="ocr")]
        raw = observe(source)
        trace = dict(current=raw, changes=[])
        source[0]["text"] = "read"
        source[0]["box"][0] = 1
        checkpoint(trace, "rec", source)
        checkpoint(trace, "merge", [])
        self.assertEqual(raw["a"]["box"][0], 0)
        self.assertEqual(raw["a"]["text"], "raw")
        self.assertEqual(trace["changes"][0]["updated"]["a"]["text"], "read")
        self.assertEqual(trace["changes"][1]["removed"], ["a"])

    def test_dots_do_not_turn_into_invented_ellipsis(self):
        with patch(
            "flowdoc.cell_model.crop_ink",
            return_value=(np.zeros((3, 18, 3)), True, False, False),
        ):
            self.assertIsNone(reread_cell(None, None, [], []))

    def test_ambiguous_bindings_require_unique_mapping(self):
        row = "(7)设t=4,t=9，求tq+p"
        for given in ("t^{q}=4,t^{p}=9", "t^{p}=4,t^{q}=9"):
            self.assertFalse(agreed_powers(given, "t^{q+p}", row, row))

    def test_lexical_deletions_and_numeric_separators(self):
        for a, b in [
            ("报表截止12:30", "报表截止1230"),
            ("利率 .75", "利率 75"),
            ("本项暂不同意调整", "本项暂同意调整"),
        ]:
            self.assertFalse(choose_line(dict(text=a, confidence=0.84), b, 0.999))

    def test_script_is_not_decimal_evidence(self):
        with fitz.open() as src:
            p = src.new_page()
            for tex, confidence in [("-1.2^{3}", 0.85), ("-1.23", 0.999)]:
                m = Mock()
                m.recognize.return_value = ("-1.23", 0.995)
                m.formula.return_value = (tex, 0.995)
                s = dict(
                    text="Label -123",
                    box=[10, 12, 170, 24],
                    source="ocr",
                    confidence=confidence,
                )
                signed_decimals(p, [s], m, [])
                self.assertEqual(s["text"], "Label -123")

    def test_repeated_operators_are_not_general_permission_to_rewrite(self):
        self.assertTrue(corroborable_change("ABC=DEF", "∠ABC=∠DEF"))
        self.assertTrue(corroborable_change("xy / uv", "∇xy / ∇uv"))
        for a, b in (
            ("x=y", "±x=±y"),
            ("12+34", "-12+-34"),
            ("K=v", "∠K=v"),
            ("A=B", "∠A=∠C"),
            ("Ag=Zn", "ag=zn"),
        ):
            self.assertFalse(corroborable_change(a, b))

    def test_independent_stack_count_when_baselines_differ(self):
        image = np.full((20, 80, 3), 255, dtype=np.uint8)
        m = Mock()
        m.formula.return_value = (r"\frac{7}{8}+3", 0.998)
        self.assertIsNone(infer_expr(m, image, "78+3"))
        self.assertEqual(
            infer_expr(m, image, "78+3", observed_fractions=1)["expr"], "[7/8]+3"
        )
        self.assertIsNone(infer_expr(m, image, "78+3", observed_fractions=2))

    def test_order_error_even_when_character_counts_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x.docx"
            word = docx.Document()
            word.add_paragraph("BA")
            word.save(f)
            ir = {
                "pages": [
                    dict(
                        number=1,
                        source=[dict(id="s", text="AB")],
                        footer="",
                        footer_ids=[],
                        sections=[
                            dict(
                                columns=[
                                    dict(blocks=[dict(kind="p", text="AB", ids=["s"])])
                                ]
                            )
                        ],
                    )
                ]
            }
            with self.assertRaisesRegex(ValueError, "order"):
                inspect_docx(f, ir)


class GridTests(unittest.TestCase):
    def test_marginalia_and_vertical_body_are_separate(self):
        for scale in (0.5, 2):

            def piece(x, y, w, h, em, vertical):
                return dict(
                    box=[a * scale for a in (x, y, x + w, y + h)],
                    size=em * scale,
                    y=y * scale,
                    vertical=vertical,
                )

            margin = [piece(15, y, 9, 9, 9, True) for y in range(50, 175, 10)]
            center = [piece(225, y, 9, 9, 9, True) for y in range(50, 175, 10)]
            main = [piece(60, y, 340, 10, 12, False) for y in range(30, 350, 16)]
            self.assertEqual(len(vertical_tracks(margin + main + center)), 2)
            self.assertTrue(marginal_track(margin, main, 450 * scale, 540 * scale))
            hanging = piece(26, 78, 330, 10, 12, False)
            self.assertTrue(
                marginal_track(margin, main + [hanging], 450 * scale, 540 * scale)
            )
            overlap = piece(18, 78, 330, 10, 12, False)
            self.assertFalse(
                marginal_track(margin, main + [overlap], 450 * scale, 540 * scale)
            )
            self.assertFalse(marginal_track(center, main, 450 * scale, 540 * scale))
            self.assertFalse(marginal_track(margin, [], 450 * scale, 540 * scale))

    def test_nested_envelope_and_crossing(self):
        axes = [0, 50, 100]
        cells = [[0, 0, 100, 100], [50, 0, 100, 50], [50, 50, 100, 100]]
        self.assertEqual(
            disjoint_grid(cells, axes, axes), [[0, 0, 50, 100], *cells[1:]]
        )
        self.assertIsNone(
            disjoint_grid(
                [[0, 0, 100, 50], [0, 0, 50, 100], [50, 50, 100, 100]], axes, axes
            )
        )

    def test_repeated_groups_only(self):
        rows = [
            [dict(box=[x, i * 15, x + 10, i * 15 + 10]) for x in (10, 40, 80)]
            for i in range(5)
        ]
        self.assertEqual(len(internal_columns(rows, 0, 100, 10)), 2)
        rows[1].pop()
        self.assertFalse(internal_columns(rows, 0, 100, 10))

    def test_header_merge_and_ownership(self):
        for scale in (0.6, 1, 2.3):
            for multiline in (True, False):

                def box(*values):
                    return [v * scale for v in values]

                t = NS(
                    row_count=2,
                    col_count=2,
                    bbox=box(0, 0, 180, 120),
                    rows=[
                        NS(cells=[box(0, 0, 180, 20), None]),
                        NS(cells=[box(0, 20, 90, 120), box(90, 20, 180, 120)]),
                    ],
                )
                page = NS(
                    number=0,
                    get_drawings=lambda: True,
                    find_tables=lambda **kw: NS(tables=[t, t]),
                )
                points = [(6, 14)] + [
                    (x, y)
                    for y in (40, 70, 100)
                    for x in ((6, 38) if multiline else (6, 96))
                ]
                spans = [
                    dict(
                        text=str(i),
                        id=str(i),
                        y=y * scale,
                        size=10 * scale,
                        box=box(x, y - 8, x + 15, y + 1),
                    )
                    for i, (x, y) in enumerate(points)
                ]
                issues = []
                tables = detect_tables(page, spans, [], issues)
                self.assertEqual(len(tables), 1)
                self.assertEqual([i["code"] for i in issues], ["overlapping_grid"])
                self.assertEqual(len(tables[0]["heights"]), 2 if multiline else 4)
                self.assertEqual(tables[0]["cells"][0]["cs"], 2)
                self.assertCountEqual(
                    [v for c in tables[0]["cells"] for v in c["ids"]],
                    [s["id"] for s in spans],
                )

    def test_uneven_gutters_and_staggered_sections(self):
        def layout(offset):
            return [
                dict(type="text", box=[a, y + dy, b, y + dy + 12])
                for a, b, dy in ((15, 175, 0), (206, 465, offset))
                for y in range(20, 200, 25)
            ]

        self.assertEqual(scan_columns(layout(0), 480, 460), [[460, [190.5, 480]]])
        self.assertIsNone(scan_columns(layout(210), 480, 460))


if __name__ == "__main__":
    unittest.main()

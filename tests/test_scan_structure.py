"""Local scan structures, counterexamples and export fidelity."""

from copy import deepcopy
from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
import docx
import numpy as np
import pymupdf as fitz
from docx.oxml.ns import qn
from lxml import etree as ET

from flowdoc.math_structure import grouped_scripts, verify_bases
from flowdoc.scan_grid import table_from_grid, rectangles, layered_tables
from flowdoc.scan_layers import propose_layer, emit_layer, verify_layers, _separate
from flowdoc.stacked_math import recover
from flowdoc.write import equation


def scan(pdf, draw, scale=1):
    with fitz.open() as source:
        original = source.new_page(width=340, height=240)
        draw(original)
        raster = original.get_pixmap(matrix=fitz.Matrix(3, 3)).tobytes()
    page = pdf.new_page(width=340 * scale, height=240 * scale)
    page.insert_image(page.rect, stream=raster)
    return page


def span(key, text, box, z=1):
    return dict(
        id=key,
        text=text,
        box=[v * z for v in box],
        confidence=0.97,
        size=10 * z,
        y=box[3] * z,
        vertical=False,
        source="ocr",
    )


def grid(pg, *, broken=False):
    for y in (40, 80, 120, 160):
        pg.draw_line((30, y), (270 if y != 160 or not broken else 175, y), width=0.8)
    for x in (30, 110, 190, 270):
        pg.draw_line((x, 80 if x == 110 else 40), (x, 160), width=0.8)
    for x, y in [(45, 65), (209, 65), (45, 103), (120, 103), (210, 145)]:
        pg.insert_text((x, y), "ABC", fontsize=10)


def cells(z):
    return [
        span(str(i), text, (x, y - 10, x + 21, y), z)
        for i, (x, y, text) in enumerate(
            [
                (45, 65, "abc"),
                (209, 65, "Θ"),
                (45, 103, "19"),
                (120, 103, "日"),
                (210, 145, "ג"),
            ]
        )
    ]


def badge(pg, color):
    for r in (30, 25):
        pg.draw_circle((161, 101), r, color=color, width=2.4)
    pg.insert_text((145, 105), "876", fontsize=14)


class ScannedGrid(TestCase):
    def test_relative_scale_and_merged_cells(self):
        for z in (0.6, 1, 1.85):
            with self.subTest(z=z), fitz.open() as pdf:
                page = scan(pdf, grid, z)
                rect = [a * z for a in (29, 39, 271, 161)]
                s = cells(z)
                t = table_from_grid(page, rect, s)
                self.assertEqual(len(t["cells"]), 8)
                self.assertEqual(t["cells"][0]["cs"], 2)
                self.assertCountEqual(
                    [k for c in t["cells"] for k in c["ids"]], t["ids"]
                )
                self.assertEqual(
                    [c["text"] for c in t["cells"] if c["text"]], [v["text"] for v in s]
                )

    def test_short_header_edges_and_sparse_multiline_body(self):
        from flowdoc.write import render_table
        from flowdoc.table_verify import _verify

        def draw(page):
            for y in (15, 32, 220):
                page.draw_line((15, y), (315, y), width=0.7)
            for x in (15, 95, 205, 315):
                page.draw_line((x, 15), (x, 32 if x == 95 else 220), width=0.7)

        for z in (0.66, 1.25):
            with fitz.open() as pdf:
                pg = scan(pdf, draw, z)
                items = [
                    span(str(i), v, (x, y - 8, x + 14, y), z)
                    for i, (x, y, v) in enumerate(
                        [
                            (25, 28, "abc"),
                            (140, 28, "XY"),
                            (240, 28, "λ"),
                            (25, 46, "7"),
                            (119, 46, "9"),
                            (40, 69, "γ"),
                            (220, 51, "14"),
                        ]
                    )
                ]
                for item in items:
                    item["size"] = 8 * z
                b = table_from_grid(pg, [v * z for v in (15, 15, 315, 220)], items)
                self.assertEqual(len(b["widths"]), 3)
                self.assertEqual(b["cells"][3]["cs"], 2)
                self.assertEqual(b["cells"][3]["text"], "7\t9\nγ")
                t = render_table(docx.Document(), b, 300 * z, 1)
                _verify(t._tbl, b)
                self.assertEqual(len(t.cell(1, 0).paragraphs), 2)
                self.assertEqual(t.cell(1, 0).vertical_alignment, 0)
                self.assertTrue(list(t.cell(1, 0)._tc.iter(qn("w:tabs"))))
                t.cell(1, 0).paragraphs[-1].text = "99"
                with self.assertRaises(ValueError):
                    _verify(t._tbl, b)

    def test_bad_edges_and_ambiguous_ownership(self):
        with fitz.open() as pdf:
            page = scan(pdf, lambda pg: grid(pg, broken=True))
            rect = [30, 40, 270, 160]
            self.assertIsNone(table_from_grid(page, rect, cells(1)))
            page = scan(pdf, grid)
            for flag in ("parts", "expr", "vertical", "latex"):
                items = cells(1)
                items[0][flag] = True
                self.assertIsNone(table_from_grid(page, rect, items))
            items = cells(1)
            items[-1]["box"] = [165, 135, 220, 145]
            self.assertIsNone(table_from_grid(page, rect, items))

    def test_non_rectangular_merges_and_interior_barrier(self):
        solid = [True, True]
        for partial in ([False, True], [False, False]):
            self.assertIsNone(
                rectangles([solid, partial, solid], [solid, [False, True], solid])
            )
        self.assertIn(
            (0, 0, 2, 1), rectangles([solid, [False, True], solid], [solid] * 3)
        )

    def test_stamp_and_grid_commit_together(self):
        for broken, occluded in ((False, False), (True, False), (False, True)):
            with self.subTest(broken=broken), fitz.open() as pdf:

                def draw(pg):
                    if not occluded:
                        badge(pg, (0.1, 0.35, 0.95))
                    grid(pg, broken=broken)
                    if occluded:
                        badge(pg, (0.1, 0.35, 0.95))

                page = scan(pdf, draw)
                items = cells(1)
                layout = [
                    dict(type="table", score=0.93, box=[30, 40, 270, 160]),
                    dict(type="seal", score=0.94, box=[127, 67, 195, 135]),
                ]
                figures = [layout[1]["box"]]
                tables = []
                layers = layered_tables(page, layout, items, figures, tables, [])
                self.assertEqual(
                    (len(layers), len(tables), len(figures)),
                    (0, 0, 1) if broken or occluded else (1, 1, 0),
                )


class SourceStamp(TestCase):
    box = [127, 67, 195, 135]

    def test_chromatic_direction_and_dark_text(self):
        for color in (
            (0.95, 0.1, 0.1),
            (0.1, 0.66, 0.38),
            (0.1, 0.18, 0.75),
            (0.73, 0.77, 0.83),
        ):
            with self.subTest(color=color), fitz.open() as pdf:
                page = scan(pdf, lambda p: badge(p, color))
                labels = [
                    span("amount", "876", [145, 93, 169, 106]),
                    span("ring", "symbol", self.box),
                ]
                layer = propose_layer(page, self.box, labels)
                self.assertEqual(layer["ids"], ["ring"])
                data, mask, rgb, *_ = _separate(page, self.box)
                pixels = cv2.imdecode(
                    np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED
                )
                self.assertFalse(np.any(pixels[~mask]))
                self.assertTrue(np.array_equal(pixels[mask, :3], rgb[mask, ::-1]))
                self.assertIsNone(propose_layer(page, page.rect, []))

    def test_neutral_and_unbacked_art_rejected(self):
        with fitz.open() as pdf:
            page = scan(pdf, lambda p: badge(p, (0.2, 0.2, 0.2)))
            self.assertIsNone(propose_layer(page, self.box, []))
            page = pdf.new_page(width=340, height=240)
            badge(page, (0.9, 0.1, 0.1))
            self.assertIsNone(propose_layer(page, self.box, []))

    def test_undeclared_moved_or_modified_graphic_rejected(self):
        with fitz.open() as pdf:
            page = scan(pdf, lambda p: badge(p, (0.88, 0.14, 0.2)))
            doc = docx.Document()
            layer = propose_layer(page, self.box, [])
            emit_layer(doc.add_paragraph("test"), page, layer)
            buf = BytesIO()
            doc.save(buf)
        with ZipFile(buf) as z:
            body = ET.fromstring(z.read("word/document.xml"))
            ir = dict(pages=[dict(scan_layers=[layer])])
            verify_layers(z, [body], ir)
            with self.assertRaises(ValueError):
                verify_layers(z, [body], dict(pages=[]))
            for tag, attr in [
                ("wp:anchor", "locked"),
                ("wp:anchor", "behindDoc"),
                ("wp:extent", "cx"),
                ("a:blip", qn("r:embed")),
                ("a:blip", qn("r:link")),
            ]:
                other = deepcopy(body)
                next(other.iter(qn(tag))).set(attr, "0")
                with self.assertRaises(ValueError):
                    verify_layers(z, [other], ir)
            next(body.iter(qn("wp:posOffset"))).text = "0"
            with self.assertRaises(ValueError):
                verify_layers(z, [body], ir)


class CompoundMath(TestCase):
    def test_groups_nested_bases_with_other_scripts_and_fractions(self):
        for expr, expected in [
            ("u+((q-r)^{k}+z)_{j}^{m}", 2),
            ("[b^{n}/a]^{p}", 1),
            ("(α-β)_{i}·(α-β)_{j}", 2),
            ("h_{1}^{2}", 0),
            ("a+b)^{c}", 0),
        ]:
            with self.subTest(expr=expr):
                p = docx.Document().add_paragraph()
                equation(p, expr, 11)
                m = p._p.find(qn("m:oMath"))
                self.assertEqual(verify_bases([m], [expr]), expected)

    def test_same_characters_different_scope(self):
        p = docx.Document().add_paragraph()
        expr = "(u+v)^{t}"
        with patch("flowdoc.math_structure.grouped_scripts", return_value={}):
            equation(p, expr, 12)
        with self.assertRaises(ValueError):
            verify_bases([p._p.find(qn("m:oMath"))], [expr])
        self.assertFalse(grouped_scripts("()^{k}"))


def display(pg, num="5", den="8", font="helv", bar=True):
    pg.insert_text((38, 123), "a+", fontsize=18, fontname=font)
    pg.insert_text((91, 123), "= b", fontsize=18, fontname=font)
    pg.insert_text((71, 110), num, fontsize=18, fontname=font)
    pg.insert_text((71, 136), den, fontsize=18, fontname=font)
    if bar:
        pg.draw_line((67, 116), (85, 116), width=1)


def expression_spans(z, num="5", den="8", lower=False):
    spans = [
        span(
            "operand",
            den if lower else num,
            (69, 120, 83, 137) if lower else (69, 94, 83, 111),
            z,
        ),
        span("base", "a+=b", (36, 106, 122, 128), z),
    ]
    layout = [
        dict(
            type="display_formula", score=0.94, box=[v * z for v in (35, 94, 127, 139)]
        )
    ]
    return spans, layout


class StackRecovery(TestCase):
    def read(
        self, page, spans, layout, token="[5/8]", expr="a+[5/8]=b", ocr=("5", "8")
    ):
        models = Mock()
        models.recognize.side_effect = [(x, 0.99) for x in ocr for _ in range(2)]
        reads = [
            dict(expr=value, confidence=0.99, votes=2, latex=value)
            for value in (expr, token)
        ]
        with patch("flowdoc.stacked_math.infer_expr", side_effect=reads):
            recover(page, spans, layout, models, [])

    def test_either_operand_preserving_baseline(self):
        for z, n, d, font in (
            (0.72, "7", "9", "helv"),
            (1, "5", "8", "tiro"),
            (1.8, "2", "6", "cour"),
        ):
            for lower in (False, True):
                with self.subTest(z=z, lower=lower), fitz.open() as pdf:
                    page = scan(pdf, lambda p: display(p, n, d, font), z)
                    spans, layout = expression_spans(z, n, d, lower)
                    initial = deepcopy(spans)
                    token = f"[{n}/{d}]"
                    self.read(page, spans, layout, token, "a+" + token + "=b", (n, d))
                    self.assertEqual(len(spans), 1)
                    self.assertEqual(spans[0]["expr"], "a+" + token + "=b")
                    self.assertEqual(spans[0]["initial"], initial)

    def test_disagreement_collision_or_missing_bar(self):
        for reason in (
            "table",
            "image",
            "seal",
            "chart",
            "conflict",
            "no_bar",
            "ocr",
            "crop",
            "sign",
            "operand",
            "overlap",
            "case",
        ):
            with self.subTest(reason=reason), fitz.open() as pdf:
                page = scan(pdf, lambda p: display(p, bar=reason != "no_bar"))
                spans, layout = expression_spans(1)
                if reason in ("table", "image", "seal", "chart"):
                    layout.append(dict(layout[0], type=reason))
                if reason == "conflict":
                    spans[1]["expr"] = "a+=b"
                if reason == "overlap":
                    spans.append(span("other", "z", [60, 120, 69, 125]))
                if reason == "operand":
                    spans[0]["text"] = "9"
                original = deepcopy(spans)
                self.read(
                    page,
                    spans,
                    layout,
                    token="[5/6]" if reason == "crop" else "[5/8]",
                    expr={"case": "A+[5/8]=b", "sign": "a-[5/8]=b"}.get(
                        reason, "a+[5/8]=b"
                    ),
                    ocr=("5", "9") if reason == "ocr" else ("5", "8"),
                )
                self.assertEqual(spans, original)


class LabelOwnership(TestCase):
    def test_other_table_reread_updates_live_evidence(self):
        from flowdoc.cell_model import model_tables

        with fitz.open() as pdf:
            page = pdf.new_page()
            spans = [
                span("logo", "mark", [130, 10, 160, 20]),
                span("value", "5", [20, 15, 32, 27]),
            ]
            tables = []
            layout = [dict(type="table", box=[10, 10, 100, 50], score=0.95)]
            grid = ([10, 100], [10, 50], [(0, 0, 1, 1)])
            with (
                patch(
                    "flowdoc.cell_model.propose_table", return_value=("wired", [], grid)
                ),
                patch(
                    "flowdoc.cell_model.reread_cell",
                    return_value=dict(text="6", confidence=0.99),
                ),
            ):
                model_tables(
                    page, layout, spans, tables, [], None, [], exclude=["logo"]
                )
            self.assertEqual(spans[1]["text"], "6")
            self.assertEqual(tables[0]["ids"], [spans[1]["id"]])
            self.assertEqual(spans[0]["id"], "logo")

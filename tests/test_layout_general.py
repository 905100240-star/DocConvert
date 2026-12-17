"""Layout invariants independent of OCR files, language, page index and fonts."""

import unittest

import docx
import pymupdf as fitz
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml.ns import qn

from flowdoc.plan import automatic_bands, plan, table_styles
from flowdoc.scan_alignment import align_scans, block_height, line_style
from flowdoc.write import render_table


def paragraph(y, scale=1):
    return dict(
        kind="p",
        role="heading",
        align="left",
        size=15 * scale,
        bold=True,
        box=[100 * scale, y, 320 * scale, y + 18 * scale],
        runs=[dict(text="Overview across layouts")],
    )


class LayoutInvariants(unittest.TestCase):
    def test_translated_heading_and_scaled_formula(self):
        for s in [0.5, 1, 2.5]:
            for y in (21, 325, 940):
                b = paragraph(y, s)
                line_style(b, 10 * s, 400 * s, 10 * s, 1)
                self.assertEqual((b["align"], b["role"]), ("center", "heading"))
                b["runs"] = [dict(expr="t", system=["[t/2]=7", "y+t=3"])]
                self.assertAlmostEqual(block_height(b, 1, 1) / b["size"], 3)

    def test_tile_ids_do_not_prove_columns(self):
        spans = [
            dict(id=f":ocr{i % 2}.{i}", box=[10, i * 18, 470, i * 18 + 14])
            for i in range(25)
        ]
        self.assertEqual(automatic_bands(spans, [], 480, 480, True), [[480, [480]]])

    def test_off_center_gutters_with_spanning_title(self):
        for s in (0.4, 1, 3):

            def scaled(box):
                return dict(size=s * 10, box=[v * s for v in box])

            for cols in [
                [(15, 145), (165, 460)],
                [(10, 105), (125, 224), (244, 326), (346, 461)],
            ]:
                spans = [
                    scaled([l, y, r, y + 12])
                    for y in range(66, 465, 18)
                    for l, r in cols
                ]
                spans.append(scaled([16, 12, 458, 37]))
                bands = automatic_bands(spans, [], 480 * s, 480 * s, True)
                self.assertEqual([len(cuts) for end, cuts in bands], [1, len(cols)])
                self.assertAlmostEqual(bands[-1][1][0] / s, cols[0][1] + 10)

    def test_staggered_fragments_are_not_columns(self):
        spans = [
            dict(size=10, box=[x, y, x + 170, y + 12])
            for x, y0 in [(10, 5), (260, 245)]
            for y in range(y0, y0 + 210, 14)
        ]
        self.assertEqual(automatic_bands(spans, [], 480, 480, True), [[480, [480]]])

    def test_table_emphasis_and_alignment_follow_source(self):
        cells = [dict(r=i, c=0, rs=1, cs=1, ids=[i], text=str(i)) for i in range(3)]
        table = dict(
            box=[10, 5, 110, 65], cells=cells, widths=[100], heights=[20] * 3, size=10
        )
        spans = [
            dict(id=i, box=[x, 10 + 20 * i, x + 20, 20 + 20 * i], bold=i == 1)
            for i, x in enumerate([85, 50, 15])
        ]
        table_styles([table], spans)
        result = render_table(docx.Document(), table, 200, 1)
        self.assertIsNone(result.rows[0]._tr.find(".//" + qn("w:tblHeader")))
        for i, alignment in enumerate([Align.RIGHT, Align.CENTER, Align.LEFT]):
            p = result.cell(i, 0).paragraphs[0]
            self.assertEqual(p.alignment, alignment)
            self.assertEqual(p.runs[0].bold, i == 1)

    def test_vertical_body_does_not_go_to_footer(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=360, height=540)
            s = dict(
                source="pdf",
                size=13,
                box=[180, 90, 193, 250],
                id="v",
                text="vertical",
                vertical=True,
                y=180,
            )
            issues = []
            ir = plan(page, [s], [], False, {}, issues)
            self.assertFalse(ir["footer_ids"])
            self.assertEqual(ir["sections"][0]["columns"][0]["blocks"][0]["ids"], ["v"])
            self.assertIn("vertical_flow_review", [i["code"] for i in issues])

    def test_multisection_keeps_shared_margins(self):
        blocks = [paragraph(24), paragraph(386)]
        page = dict(
            scan=True,
            sections=[
                dict(columns=[dict(width=400, blocks=[b])], gap=10) for b in blocks
            ],
            margins=[10, 10, 10, 10],
            scale=[1, 1],
        )
        align_scans(dict(specialist_calls={"rec": 1}, pages=[page]))
        self.assertEqual([b["align"] for b in blocks], ["center", "center"])
        self.assertEqual(page["margins"], [10] * 4)


class TableSafety(unittest.TestCase):
    def test_word_column_capacity(self):
        from flowdoc.cell_model import topology

        for cols in (63, 64):
            rects = [
                [x, y, x + 10, y + 10] for y in (0, 10) for x in range(0, cols * 10, 10)
            ]
            self.assertEqual(bool(topology(rects)), cols == 63)

    def test_split_ownership_and_boundary(self):
        from flowdoc.table_grid import grid_buckets

        cells = [[0, 0, 20, 10], [0, 10, 10, 20], [10, 10, 20, 20]]
        edges = [0, 10, 20]
        span = dict(box=[7, 8, 13, 12])
        result = grid_buckets(cells, edges, edges, [span])
        self.assertEqual([v[-1] for v in result], [[], [], [span]])
        self.assertFalse(grid_buckets(cells + [cells[0]], edges, edges, [span]))
        self.assertFalse(grid_buckets(cells[:-1], edges, edges, [span]))

    def test_unequal_table_pair(self):
        from flowdoc.write import group_neighbors

        left = dict(kind="table", box=[10, 30, 70, 95])
        right = dict(kind="table", box=[90, 20, 260, 94])
        (panel,) = group_neighbors([right, left])
        self.assertEqual(panel["widths"], [70, 180])
        self.assertEqual(panel["rows"], [[[left], [right]]])

    def test_disjoint_merges_preserve_remaining_cells(self):
        from unittest.mock import patch

        cells = [
            dict(text=str(i), r=r, c=c, rs=rs, cs=cs)
            for i, (r, c, rs, cs) in enumerate(
                [(0, 0, 1, 2), (0, 2, 2, 1), (1, 0, 2, 1), (1, 1, 1, 1), (2, 1, 1, 2)]
            )
        ]
        model = dict(widths=[40, 40, 40], heights=[20, 20, 20], cells=cells, size=10)
        with patch(
            "docx.table.Table.cell", side_effect=AssertionError("quadratic access")
        ):
            t = render_table(docx.Document(), model, 120, 1)
        self.assertEqual(
            [[c.text for c in row.cells] for row in t.rows],
            [["0", "0", "1"], ["2", "3", "1"], ["2", "4", "4"]],
        )

    def test_nested_table_does_not_compress_math(self):
        from flowdoc.write import equation, make_table

        cell = docx.Document().add_table(1, 1).cell(0, 0)
        p = cell.paragraphs[0]
        equation(p, "u+v=7", 10)
        p.paragraph_format.line_spacing = 1.0
        make_table(cell, [40, 40], 2, True)
        self.assertEqual(p.paragraph_format.line_spacing, 1.0)

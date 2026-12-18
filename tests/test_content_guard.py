"""Synthetic document-family tests for source accounting and drawing recovery."""

import unittest
from collections import Counter

import pymupdf as fitz

from flowdoc.content_guard import account, inventory, isolated_vectors, vector_panel


def ocr(sid, text, box, size):
    return {
        "id": sid,
        "source": "ocr",
        "text": text,
        "box": list(box),
        "size": size,
        "vertical": False,
    }


def planned(spans, blocks, number=1):
    return {
        "sections": [{"columns": [{"blocks": blocks}]}],
        "number": number,
        "source": spans,
        "header_ids": [],
        "footer_ids": [],
    }


class SourceGuardTests(unittest.TestCase):
    def blank_page(self, width, height):
        doc = fitz.open()
        self.addCleanup(doc.close)
        return doc.new_page(width=width, height=height)

    def geometry(self, scale=1, *, grid=False, bridge=False, offset=0):
        """Two nonidentical vector regions with isolated dimension labels."""
        pg = self.blank_page((600 + offset) * scale, (400 + offset) * scale)
        matrix = fitz.Matrix(scale, scale).pretranslate(offset, offset)
        spans = []
        layout = []
        for idx, bounds in enumerate(((35, 35, 302, 355), (346, 54, 559, 335))):
            rect = fitz.Rect(bounds) * matrix
            layout.append({"type": "image", "box": list(rect), "score": 0.91})
            shape = pg.new_shape()

            def pt(u, v, rect=rect):
                return (rect.x0 + u * rect.width, rect.y0 + v * rect.height)

            def line(a, b, shape=shape):
                shape.draw_line(pt(*a), pt(*b))
                shape.finish(width=scale, closePath=False)

            for k in range(6):
                f = k / 5
                line((0, f), (1, f))
                line((f, 0), (f, 1))
            if not grid:
                for row in range(5):
                    for col in range(5):
                        x, y = col / 5, row / 5
                        line((x, y), (x + 0.2, y + 0.2))
                        line((x + 0.2, y), (x, y + 0.2))
                        line((x + 0.1, y + 0.05), (x + 0.15, y + 0.17))
                for cx, cy in ((0.25, 0.35), (0.8, 0.75)):
                    shape.draw_circle(pt(cx, cy), rect.width / 13)
                    shape.finish(width=scale)
            shape.commit()
            for k, (x, y) in enumerate(((0.2, 0.1), (0.75, 0.55), (0.3, 0.88))):
                spans.append(
                    ocr(
                        f"{idx}.{k}",
                        str(k),
                        fitz.Rect(pt(x, y), pt(x + 0.04, y + 0.04)),
                        8 * scale,
                    )
                )
        if bridge:
            pg.draw_line(
                (100 * scale, 200 * scale), (500 * scale, 200 * scale), width=scale
            )
        return pg, spans, layout

    def test_dense_vectors_across_scales_and_origins(self):
        for scale, offset in ((0.5, 0), (1, 40), (2, 10)):
            with self.subTest(scale=scale, offset=offset):
                page, spans, layout = self.geometry(scale, offset=offset)
                # Detector order must not determine the order of regions.
                boxes = isolated_vectors(page, spans, layout[::-1])
                self.assertEqual(len(boxes), 2)
                self.assertLess(boxes[0][2], boxes[1][0])
                for b, pred in zip(boxes, layout):
                    self.assertLessEqual(
                        max(abs(x - y) for x, y in zip(b, pred["box"])), 2 * scale
                    )
                panel = vector_panel(boxes, spans)
                cells = panel["rows"][0]
                self.assertEqual(len(cells), 2)
                self.assertEqual(
                    Counter(x for c in cells for x in c[0]["ids"]),
                    Counter(s["id"] for s in spans),
                )
                self.assertAlmostEqual(
                    sum(panel["widths"]), panel["box"][2] - panel["box"][0]
                )
                ir = planned(spans, [panel])
                account(page, ir, inventory(page, layout), [])
                check = ir["coverage"]
                self.assertFalse(check["unresolved"])
                self.assertEqual(set(check["source_owners"].values()), {"figure"})

    def test_continuous_ink_cannot_be_split_at_predicted_gap(self):
        pg, spans, layout = self.geometry(bridge=True)
        self.assertFalse(isolated_vectors(pg, spans, layout))

    def test_axis_aligned_grids_not_drawings(self):
        for factor in (0.5, 2):
            pg, spans, layout = self.geometry(factor, grid=True)
            self.assertFalse(isolated_vectors(pg, spans, layout))

    def test_protected_roles_and_text_keep_their_own_objects(self):
        page, spans, layout = self.geometry()
        self.assertFalse(isolated_vectors(page, spans, [layout[0]]))
        for role in ("table", "text", "display_formula"):
            with self.subTest(role=role):
                guard = {"type": role, "score": 0.99, "box": layout[1]["box"]}
                self.assertFalse(isolated_vectors(page, spans, layout + [guard]))
        for item in (
            {"source": "pdf"},
            {"expr": "a+b"},
            {
                "text": "long independent prose in one horizontal line",
                "box": [60, 40, 250, 55],
            },
            {"box": [311, 105, 337, 116]},
        ):
            with self.subTest(item=item):
                edited = [{**spans[0], **item}] + spans[1:]
                self.assertFalse(isolated_vectors(page, edited, layout))

    def test_bitmap_is_inventoried_but_not_accepted_as_vector_label(self):
        page, spans, layout = self.geometry()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 30, 15), False)
        pix.clear_with(120)
        page.insert_image(fitz.Rect(70, 80, 130, 110), pixmap=pix)
        self.assertFalse(isolated_vectors(page, spans, layout))
        regions = inventory(page, [])
        self.assertEqual([r["role"] for r in regions], ["bitmap"])
        self.assertEqual(regions[0]["box"], [70, 80, 130, 110])

    def test_unproposed_large_ink_independently_raises_review(self):
        for scale in (0.5, 1.5):
            with self.subTest(scale=scale):
                page = self.blank_page(400 * scale, 500 * scale)
                r = fitz.Rect(110, 120, 248, 230) * fitz.Matrix(scale, scale)
                page.draw_rect(r, color=None, fill=(0, 0, 0))
                ir = planned([], [], number=8)
                issues = []
                account(page, ir, inventory(page, []), issues)
                self.assertIn("unassigned_ink", ir["coverage"]["unresolved"])
                self.assertGreater(ir["coverage"]["unclaimed_pixels"], 0)
                self.assertTrue(
                    any(
                        v["code"] == "source_coverage_review"
                        and v["page"] == ir["number"]
                        for v in issues
                    )
                )
                kept = planned([], [{"kind": "figure", "ids": [], "box": list(r)}])
                issues = []
                account(page, kept, inventory(page, []), issues)
                self.assertFalse(kept["coverage"]["residual"])
                self.assertFalse(issues)

    def test_text_cannot_discharge_table_or_figure(self):
        page = self.blank_page(300, 400)
        spans = [ocr("one", "value", [10, 10, 80, 24], 12)]
        entries = [
            {"type": t, "box": [5, 5, 160, 130], "score": 0.95}
            for t in ("chart", "table")
        ]
        doc = planned(spans, [{"kind": "p", "box": spans[0]["box"], "ids": ["one"]}])
        issues = []
        account(page, doc, inventory(page, entries), issues)
        self.assertTrue({"chart", "table"}.issubset(doc["coverage"]["unresolved"]))
        self.assertTrue(issues)

    def test_encoding_warning_applies_to_header_but_not_graphic_label(self):
        page = self.blank_page(240, 260)
        item = ocr("symbol", "\ufffd", [22, 14, 39, 27], 10)
        ir = planned([item], [])
        ir["header_ids"].append("symbol")
        account(page, ir, [], [])
        self.assertEqual(ir["coverage"]["source_owners"]["symbol"], "header")
        self.assertIn("encoding", ir["coverage"]["unresolved"])
        ir = planned(
            [item], [{"kind": "figure", "box": [15, 10, 70, 60], "ids": ["symbol"]}]
        )
        account(page, ir, [], [])
        self.assertNotIn("encoding", ir["coverage"]["unresolved"])

    def test_lone_slash_or_local_slanted_symbol_does_not_turn_a_grid_into_drawing(self):
        pg, spans, layout = self.geometry(grid=True)
        pg.draw_line((50, 50), (75, 75))
        self.assertFalse(isolated_vectors(pg, spans, layout))
        pg.draw_line((75, 50), (50, 75))
        self.assertFalse(isolated_vectors(pg, spans, layout))

    def test_unowned_text_cannot_hide_missing_ink(self):
        page = self.blank_page(400, 460)
        box = [55, 70, 226, 118]
        page.draw_rect(box, fill=(0, 0, 0))
        ir = planned([ocr("orphan", "text", box, 10)], [])
        account(page, ir, [{"role": "text", "box": box}], [])
        self.assertIn("unowned_text", ir["coverage"]["unresolved"])
        self.assertIn("unassigned_ink", ir["coverage"]["unresolved"])
        self.assertEqual(ir["coverage"]["regions"][0]["status"], "unresolved")

    def test_background_is_not_a_whole_page_solution(self):
        page = self.blank_page(300, 400)
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80), False)
        pix.clear_with(150)
        page.insert_image(page.rect, pixmap=pix)
        ir = planned([], [])
        account(page, ir, inventory(page, []), [])
        self.assertIn("unassigned_ink", ir["coverage"]["unresolved"])
        self.assertEqual(ir["coverage"]["regions"][0]["status"], "page_layer")

    def test_proposed_table_needs_an_actual_data_table(self):
        page = self.blank_page(300, 400)
        box = [40, 60, 250, 105]
        ir = planned(
            [ocr("cell", "123", [50, 70, 80, 84], 12)],
            [{"kind": "table", "ids": ["cell"], "box": box}],
        )
        account(page, ir, [{"role": "table", "box": box}], [])
        self.assertEqual(ir["coverage"]["regions"][0]["status"], "table")
        self.assertFalse(ir["coverage"]["unresolved"])

    def test_scattered_obliques_do_not_authorize_adjacent_numeric_table(self):
        pg, spans, layout = self.geometry(grid=True)
        pg.draw_line((40, 40), (120, 160))
        pg.draw_line((139, 268), (253, 143))
        spans = spans[:3]
        body = fitz.Rect(layout[1]["box"])
        for i in range(5):
            for j in range(5):
                x = body.x0 + (i + 0.25) * body.width / 5
                y = body.y0 + (j + 0.25) * body.height / 5
                spans.append(
                    ocr(f"cell-{i}-{j}", str(10 * i + j), [x, y, x + 10, y + 10], 8)
                )
        self.assertFalse(isolated_vectors(pg, spans, layout))

    def test_unexplained_text_lines_in_partially_owned_region(self):
        page = self.blank_page(500, 700)
        page.insert_text((20, 42), "heading", fontsize=14)
        item = ocr("header", "heading", [20, 26, 135, 46], 14)
        ir = planned([item], [{"kind": "p", "ids": ["header"], "box": item["box"]}])
        for y in range(110, 620, 20):
            page.insert_text((30, y), "Some residual text omitted by OCR", fontsize=12)
        account(page, ir, [{"role": "text", "box": [15, 22, 480, 650]}], [])
        self.assertTrue(ir["coverage"]["unresolved"])

    def test_axis_numbers_are_not_a_body_matrix(self):
        page, _, layout = self.geometry()
        spans = []
        for i, d in enumerate(layout):
            box = fitz.Rect(d["box"])
            for row in range(1, 6):
                y = box.y0 + row * box.height / 6
                for side, x in enumerate((box.x0 + 3, box.x1 - 13)):
                    spans.append(
                        ocr(f"{i}.{row}.{side}", str(row), [x, y, x + 10, y + 10], 8)
                    )
        self.assertEqual(len(isolated_vectors(page, spans, layout)), 2)

    def test_isolated_rules_and_specks_do_not_prove_missing_prose(self):
        page = self.blank_page(420, 600)
        for y in range(60, 460, 24):
            page.draw_line((80, y), (360, y), width=0.3)
            page.draw_circle((24, y), 0.5)
        item = ocr("text", "body", [50, 10, 150, 25], 14)
        ir = planned([item], [{"kind": "p", "ids": ["text"], "box": item["box"]}])
        account(page, ir, [], [])
        self.assertFalse(ir["coverage"]["unresolved"])

    def test_covered_glyphs_inside_owned_table_not_counted_twice(self):
        page = self.blank_page(500, 700)
        for y in range(110, 620, 20):
            page.insert_text((30, y), "Already accounted for in table", fontsize=12)
        box = [10, 50, 480, 660]
        ir = planned([], [{"kind": "table", "ids": [], "box": box}])
        account(page, ir, [{"role": "table", "box": box}], [])
        self.assertFalse(ir["coverage"]["unresolved"])

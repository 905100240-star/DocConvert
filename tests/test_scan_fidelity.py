"""Independent structure tests for crop coverage, drawing groups and spacing."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pymupdf as fitz

from flowdoc.coverage_detail import cell_residuals, inspect_inside
from flowdoc.native_spacing import calibrate_native
from flowdoc.placement import leaves
from flowdoc.plan import para
from flowdoc.scan_alignment import panel_pitch
from flowdoc.scan_bands import arrange
from flowdoc.scan_style import reverse_colors


class EvidenceTests(TestCase):
    def test_detector_inside_claimed_cell(self):
        for scale in (1, 3):
            with self.subTest(scale=scale):
                gray = np.full((60, 120), 255, np.uint8)
                gray[32:44, 40:44] = 0
                gray[32:44, 54:58] = 0
                gray[42:44, 40:58] = 0
                gray = np.repeat(np.repeat(gray, scale, axis=0), scale, axis=1)
                cell = {
                    "r": 2,
                    "c": 1,
                    "box": [0, 0, 120, 60],
                    "text": "X",
                    "ids": ["k"],
                }
                table = {"box": cell["box"], "cells": [cell]}
                det = [fitz.Rect(33, 28, 64, 48)]
                src = {"k": {"box": [37, 5, 61, 23]}}
                result = list(cell_residuals(gray, scale, table, src, det))
                self.assertEqual([r["reason"] for r in result], ["unread_cell_ink"])
                self.assertEqual(result[0]["row"], 2)
                src["k"]["box"] = [37, 31, 60, 45]
                self.assertEqual(list(cell_residuals(gray, scale, table, src, det)), [])
                # Ambiguous overlapping cells must not assign the detection.
                table["cells"].append(dict(cell, ids=[]))
                self.assertFalse(list(cell_residuals(gray, scale, table, src, det)))

    def test_rules_and_noise_do_not_create_text(self):
        image = np.full((50, 60), 255, np.uint8)
        image[21:23] = 0
        image[12:14, 28:30] = 0
        cell = {"r": 0, "c": 0, "box": [0, 0, 60, 50], "text": "", "ids": []}
        self.assertFalse(
            list(
                cell_residuals(
                    image,
                    1,
                    {"box": cell["box"], "cells": [cell]},
                    {},
                    [fitz.Rect(cell["box"])],
                )
            )
        )

    def test_same_line_separate_conflict(self):
        span = {
            "id": "a",
            "box": [0, 0, 60, 14],
            "text": "12°C X4",
            "inline_tokens": [{}],
            "rejected_reading": {"text": "12℃ X5"},
        }
        pg = {
            "number": 2,
            "source": [span],
            "evidence": {
                "inline_tokens": {
                    "review": [{"box": span["box"], "reason": "uncertain"}]
                }
            },
        }
        details = inspect_inside(pg, [], [], {"a": "p"}, None, 1, [])
        self.assertEqual(
            {d["reason"] for d in details}, {"value_conflict", "inline_conflict"}
        )
        span["rejected_reading"]["text"] = "12℃ X4"
        self.assertEqual(len(inspect_inside(pg, [], [], {"a": "p"}, None, 1, [])), 1)

    def test_reverse_foreground_requires_distributed_contrast(self):
        for color in [(15, 88, 110), (126, 12, 30)]:
            rgb = np.full((36, 180, 3), color, np.uint8)
            rgb[6:30, 6::8] = 250
            self.assertIsNotNone(reverse_colors(rgb))
            rgb[:, 90:] = color
            self.assertIsNone(reverse_colors(rgb))
        self.assertIsNone(reverse_colors(np.full((20, 60, 3), 255, np.uint8)))


class GeometryTests(TestCase):
    def test_joined_unicode_runs_have_no_usable_offsets(self):
        from flowdoc.native_spacing import _measure

        source = [
            {"id": str(i), "text": text, "size": 9, "y": y, "box": [x, y - 9, x + 7, y]}
            for i, (text, x, y) in enumerate(
                [("e", 10, 30), ("\u0301", 13, 30), ("X", 10, 42)]
            )
        ]
        column = {"blocks": [{"ids": ["0", "1", "2"]}], "width": 200}
        pg = {
            "native_flow": True,
            "source": source,
            "sections": [{"columns": [column]}],
        }
        with fitz.open() as doc:
            doc.new_page().insert_text((10, 30), "éX")
            self.assertEqual(_measure({"pages": [pg]}, doc), ({}, set(), {}))

    def test_caption_overlap_requires_white_gap(self):
        from flowdoc.scan_bands import _trim_overlap

        pic = {"box": [42, 33, 120, 88]}
        caption = {"box": [60, 85, 101, 100]}
        self.assertIsNone(_trim_overlap(pic, caption, None))
        with fitz.open() as d:
            p = d.new_page()
            p.draw_rect([65, 87, 92, 96], fill=(0, 0, 0))
            b = _trim_overlap(pic, caption, p)
            self.assertLess(b["box"][3], 87)
            p.draw_rect([70, 80, 80, 92], fill=(0, 0, 0))
            self.assertIsNone(_trim_overlap(pic, caption, p))

    def test_column_limit_and_empty_slots(self):
        from flowdoc.table_grid import MAX_COLUMN_EDGES

        images = [
            {"kind": "figure", "box": [i * 10, i % 2 * 9, i * 10 + 7, 36]}
            for i in range(MAX_COLUMN_EDGES)
        ]
        self.assertEqual(arrange(images, {}, [], 5), images)
        row = {"kind": "panel", "placed": True, "rows": [[[], [images[0]]]]}
        panel_pitch(row, 1, 1)
        self.assertNotIn("restored_gaps", row)

    def group(self, scale=1, side=1):
        def rect(x, y, u, v):
            if side < 0:
                x, u = 220 - u, 220 - x
            return [
                (12 + x) * scale,
                (6 + y) * scale,
                (12 + u) * scale,
                (6 + v) * scale,
            ]

        def pic(x, y, u, v):
            return {"kind": "figure", "box": rect(x, y, u, v), "ids": []}

        def line(name, value, x, y, u):
            item = {
                "source": "ocr",
                "id": name,
                "text": value,
                "size": 10 * scale,
                "box": rect(x, y, u, y + 9),
                "y": (14 + y) * scale,
            }
            src[name] = item
            return para([[item]], 80 * scale, item["box"][0], 10 * scale)

        src = {}
        blocks = [
            pic(165, 0, 213, 72),
            line("a", "abcd", 0, 2, 85),
            pic(100, 3, 155, 30),
            line("b", "文字", 0, 20, 80),
            line("cap", "η", 115, 31, 140),
            line("c", "data", 0, 38, 79),
            pic(100, 46, 155, 69),
            line("d", "abc", 0, 56, 72),
        ]
        titles = [{"box": src["cap"]["box"], "type": "figure_title", "score": 0.94}]
        return blocks, src, titles

    def test_sides_scales_and_ownership(self):
        for scale in (0.8, 1.8, 3):
            for side in (-1, 1):
                blocks, s, t = self.group(scale, side)
                (panel,) = arrange(blocks, s, t, 10 * scale)
                self.assertEqual(panel["method"], "stacked_drawings")
                self.assertCountEqual(
                    [k for b in leaves(panel) for k in b["ids"]], s.keys()
                )
                self.assertEqual(
                    [k for b in leaves(panel) for k in b["ids"] if k != "cap"],
                    list("abcd"),
                )

    def test_no_title_evidence_or_crossing_prose(self):
        blocks, s, t = self.group()
        self.assertEqual(len(arrange(blocks, s, [], 10)), len(blocks))
        blocks[1]["box"][2] = 146
        self.assertEqual(len(arrange(blocks, s, t, 10)), len(blocks))

    def test_picture_row_rejects_overlap_and_labels(self):
        seq = [
            {"kind": "figure", "box": [0, 0, 55, 80]},
            {"kind": "figure", "box": [70, 22, 125, 52]},
        ]
        self.assertEqual(arrange(seq, {}, [], 12)[0]["method"], "staggered_drawings")
        seq[1]["box"][0] = 42
        self.assertEqual(arrange(seq, {}, [], 12), seq)
        seq[1].update(choice={"text": "b"}, box=[70, 22, 125, 52])
        self.assertEqual(arrange(seq, {}, [], 12), seq)

    def test_gap_budget(self):
        for height in (40, 45, 100):
            group = [
                {
                    "kind": "p",
                    "box": [3, y, 90, y + 10],
                    "size": 10,
                    "leading": 12,
                    "lines": 1,
                    "runs": [{"text": "z"}],
                }
                for y in (3, 31, 60)
            ]
            image = {"kind": "figure", "box": [100, 0, 170, height]}
            panel = {"kind": "panel", "placed": True, "rows": [[group, [image]]]}
            panel_pitch(panel, 1, 1)
            if height == 40:
                self.assertNotIn("restored_gaps", panel)
            elif height == 45:
                # The figure includes 1.7 pt of inline clearance. Three
                # 12 pt lines and a 10 pt reserve leave 0.7 pt to share.
                self.assertAlmostEqual(panel["restored_gaps"], 0.7)
            else:
                self.assertEqual(panel["restored_gaps"], 33)

    def test_tracking_rolls_back_on_spill(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "trial.docx"
            with fitz.open() as doc:
                doc.new_page()
                doc.save(path.with_suffix(".pdf"))
            b = {}
            ir = {"pages": [{"native_flow": True}]}
            history = []

            def fake_render(target, *args):
                target.with_suffix(".pdf").write_bytes(
                    path.with_suffix(".pdf").read_bytes()
                )
                return {"pages": 2, "spill": [1], "matched_anchors": 4}

            with (
                patch(
                    "flowdoc.native_spacing._measure",
                    return_value=({}, set(), {(0, 0): (b, 0.3)}),
                ),
                patch("flowdoc.quality.compile_doc"),
                patch("flowdoc.quality.inspect_docx"),
                patch("flowdoc.quality.render", side_effect=fake_render),
            ):
                calibrate_native(
                    None,
                    ir,
                    path,
                    path,
                    {"pages": 1, "spill": [], "matched_anchors": 4},
                    history,
                    {},
                    "word",
                )
            self.assertNotIn("tracking", b)
            self.assertFalse(history[0]["accepted"])

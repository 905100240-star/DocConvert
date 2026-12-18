from copy import deepcopy
from unittest import TestCase

import pymupdf as fitz

from flowdoc.scan_blanks import recover


def _scan(pdf, *, z=1, offset=0, width=120, mark="solid", rule=True):
    """Build a bitmap-only scan with no accessible vector or text objects."""
    with fitz.open() as draft:
        p = draft.new_page(width=360, height=180)
        p.insert_text((40, 80), "Test", fontsize=14)
        if rule:
            p.draw_line((78, 83), (78 + width, 83), width=0.8)
        center = 93 + offset
        black = (0, 0, 0)
        if mark in ("solid", "hollow", "double", "ink"):
            p.draw_polyline(
                [(center, 68), (center - 6, 80), (center + 6, 80)],
                closePath=True,
                width=0.6,
                fill=None if mark == "hollow" else black,
            )
            if mark == "double":
                p.draw_polyline(
                    [(center + 30, 68), (center + 24, 80), (center + 36, 80)],
                    closePath=True,
                    width=0.6,
                    fill=black,
                )
            if mark == "ink":
                p.insert_text((center + 18, 80), "123", fontsize=14)
        if mark == "down":
            p.draw_polyline(
                [(center, 80), (center - 6, 68), (center + 6, 68)],
                closePath=True,
                fill=black,
            )
        if mark == "dot":
            p.draw_circle((center, 74), 6, fill=black)
        if mark == "box":
            p.draw_rect((center - 6, 68, center + 6, 80), fill=black)
        if mark == "letter":
            p.insert_text((center - 5, 80), "A", fontsize=15)
        image = p.get_pixmap(matrix=fitz.Matrix(3, 3)).tobytes()
    pg = pdf.new_page(width=360 * z, height=180 * z)
    pg.insert_image(pg.rect, stream=image)
    return pg


def _span(z=1):
    return {
        "id": "p",
        "box": [40 * z, 66 * z, 70 * z, 82 * z],
        "text": "Test",
        "y": 80 * z,
        "size": 14 * z,
        "source": "ocr",
        "vertical": False,
        "confidence": 0.97,
    }


class ScanBlanks(TestCase):
    def test_scale_placement_language_and_trace(self):
        for z, offset, width, text in (
            (0.6, 0, 60, "Terms"),
            (1, 60, 132, "填空"),
            (2, 111, 210, "Δοκιμή"),
        ):
            with self.subTest(z=z), fitz.open() as pdf:
                page = _scan(pdf, z=z, offset=offset, width=width)
                anchor = _span(z)
                anchor["text"] = text
                spans = [deepcopy(anchor)]
                issues = []
                self.assertIs(recover(page, spans, [], issues), spans)
                self.assertEqual(len(spans), 2)
                self.assertEqual(spans[0], anchor)
                item = spans[1]
                self.assertEqual(item["method"], "scan_blank")
                self.assertEqual(item["text"], "▲")
                self.assertEqual(item["blank_ranges"], [(0, 1)])
                self.assertEqual(item["anchor_id"], anchor["id"])
                left, _, right, _ = item["blank_rules"][0]["box"]
                self.assertAlmostEqual((right - left) / z, width, delta=2)
                self.assertEqual(issues[0]["ids"], [item["id"]])
                self.assertTrue(issues[0]["added"])
                recover(page, spans, [], issues)
                self.assertEqual(len(issues), 1)
                self.assertEqual(len(spans), 2)

    def test_keep_prior_reading_and_mark_existing_glyph(self):
        with fitz.open() as pdf:
            page = _scan(pdf)
            spans = [dict(_span(), box=[40, 66, 105, 82], text="Test ▲")]
            issues = []
            recover(page, spans, [], issues)
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0]["text"], "Test ▲")
            self.assertEqual(spans[0]["blank_ranges"], [(5, 6)])
            self.assertFalse(issues[0]["added"])
            recover(page, spans, [], issues)
            self.assertEqual(len(issues), 1)

    def test_never_change_or_duplicate_an_unresolved_reading(self):
        with fitz.open() as pdf:
            page = _scan(pdf)
            for value in ("A", "△", "–", "6", "▲ ▲"):
                for confidence in (0.3, 0.99):
                    spans = [
                        _span(),
                        dict(
                            _span(),
                            id="other",
                            box=[86, 65, 100, 81],
                            confidence=confidence,
                            text=value,
                        ),
                    ]
                    before = deepcopy(spans)
                    recover(page, spans, [], [])
                    self.assertEqual(spans, before)

    def test_ambiguous_shapes_and_filled_fields_are_not_blanks(self):
        for shape in (
            "down",
            "dot",
            "box",
            "hollow",
            "none",
            "double",
            "ink",
            "letter",
            "no_rule",
        ):
            with self.subTest(shape=shape), fitz.open() as pdf:
                page = _scan(
                    pdf,
                    mark="solid" if shape == "no_rule" else shape,
                    rule=shape != "no_rule",
                )
                spans = [_span()]
                issues = []
                recover(page, spans, [], issues)
                self.assertEqual(spans, [_span()])
                self.assertFalse(issues)

    def test_neighbor_and_protected_regions(self):
        with fitz.open() as pdf:
            page = _scan(pdf)
            for attrs in (
                {"vertical": True},
                {"source": "native"},
                {"expr": "t"},
                {"confidence": 0.31},
                {"text": "Test▲"},
                {"y": 30},
                {"box": [1, 65, 10, 80]},
                {"hidden": True},
            ):
                spans = [dict(_span(), **attrs)]
                before = deepcopy(spans)
                recover(page, spans, [], [])
                self.assertEqual(spans, before)
            for role in (
                "image",
                "chart",
                "seal",
                "table",
                "inline_formula",
                "display_formula",
            ):
                spans = [_span()]
                recover(page, spans, [{"type": role, "box": [88, 60, 130, 85]}], [])
                self.assertEqual(spans, [_span()])

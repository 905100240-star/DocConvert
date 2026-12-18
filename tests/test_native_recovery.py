import unittest
from unittest.mock import Mock

import pymupdf as fitz

from flowdoc.native_recovery import recover_native, supplement_mixed, verify_line


def span(key, rect, text, **more):
    return dict(
        id=key, box=list(rect), text=text, size=10, source="pdf", vertical=False, **more
    )


def glyph_run(page, raw):
    cells = []
    for i, c in enumerate(raw):
        b = fitz.Rect(10 + i * 10, 30, 20 + i * 10, 40)
        page.draw_rect(b + (2, 2, -2, -2), color=(0, 0, 0))
        cells.append((ord(c), i + 1, None, b))
    return fitz.Rect(10, 30, 10 + len(raw) * 10, 40), cells


class NativeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.doc = doc = fitz.open()
        self.addCleanup(doc.close)
        self.page = doc.new_page()
        self.models = Mock()

    def test_broken_prose_and_disagreement(self):
        raw = "\ufffd" * 6
        box, cells = glyph_run(self.page, raw)
        for a, b, expected in (
            ("Sample", "Sample", True),
            ("abcdef", "abcDef", False),
            ("test", "test", False),
            ("abc456", "abc456", False),
        ):
            self.models.recognize.side_effect = [(a, 0.99), (b, 0.99)]
            value, _ = verify_line(self.page, self.models, box, raw, cells)
            self.assertEqual(value is not None, expected)

    def test_ambiguous_digits_are_not_overwritten(self):
        raw = "\ufffd\ufffd9\ufffd\ufffd"
        box, cells = glyph_run(self.page, raw)
        self.models.recognize.return_value = ("ABXCD", 0.999)
        value, reason = verify_line(self.page, self.models, box, raw, cells)
        self.assertIsNone(value)
        self.assertEqual(reason, "source_conflict")

    def test_private_use_separator_requires_clean_gutter(self):
        for scale in (1, 2):
            for icons in (False, True):
                page = self.doc.new_page()
                x = 100 * scale
                b = fitz.Rect(x - 10 * scale, 20, x + 10 * scale, 20 + 100 * scale)
                if icons:
                    for i in range(10):
                        page.draw_circle(
                            (x, 20 + (i + 0.5) * 10 * scale), 3 * scale, color=(0, 0, 0)
                        )
                else:
                    page.draw_line((x, b.y0), (x, b.y1), width=0.35 * scale)
                run = span("rule", b, "\ue023" * 10)
                run.update(size=10 * scale, vertical=True)
                items = [run] + [
                    span(str((i, j)), [i, j, i + 10, j + 8], "text")
                    for i in (x - 40, x + 30)
                    for j in (25, 55)
                ]
                issues = []
                recover_native(page, items, [], self.models, issues)
                self.assertEqual(run in items, icons)
                if not icons:
                    self.assertEqual(issues[0]["code"], "decorative_rule")
                    self.assertEqual(issues[0]["original"], run["text"])

    def test_partial_overlay_and_repeated_proposals(self):
        old = span("native", [30, 35, 65, 46], "Test")
        proposal = [30, 30, 135, 90]
        additions = [
            {
                "id": str(y),
                "text": "read",
                "box": [30, y, 122, y + 11],
                "confidence": 0.99,
                "source": "ocr",
            }
            for y in (35, 64)
        ]
        ocr = Mock()
        ocr.read.return_value = additions
        spans = [old]
        images = [[20, 15, 200, 155]]
        layout = [{"type": "text", "score": 0.95, "box": proposal}] * 2
        issues = []
        supplement_mixed(self.page, ocr, spans, images, layout, issues)
        self.assertEqual(spans, [old, additions[1]])
        self.assertEqual(len(images), 1)
        self.assertEqual(len(issues), 1)

    def test_figures_and_vertical_text_are_protected(self):
        img = [20, 20, 150, 120]
        layout = [{"type": k, "score": 0.99, "box": img} for k in ("image", "text")]
        items = [span("graphic", [35, 35, 125, 45], "\ufffd" * 9)]
        recover_native(self.page, items, layout, self.models, [])
        supplement_mixed(self.page, self.models, items, [img], layout, [])
        self.models.read.assert_not_called()
        self.models.recognize.assert_not_called()

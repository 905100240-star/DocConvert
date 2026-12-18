"""A missing scan line needs agreement between geometry, ink and local OCR."""

import unittest
from unittest.mock import Mock

import pymupdf as fitz

from flowdoc.detector6 import supplement
from flowdoc.scan_rescue import prose


class ScanRescueTests(unittest.TestCase):
    def setup_rows(self, scale=1, *, fill=True, left=40, top=65):
        doc = fitz.open()
        self.addCleanup(doc.close)
        page = doc.new_page(width=400 * scale, height=210 * scale)
        content = "Evidence before recovery"
        lines = ["Previous paragraph content", content, "A different paragraph follows"]
        spans = []
        boxes = []
        for i, line in enumerate(lines):
            x = left * scale
            y = (top + i * 24) * scale
            if i != 1 or fill:
                page.insert_text((x, y), line, fontsize=13 * scale)
            width = fitz.get_text_length(line, fontsize=13 * scale)
            box = fitz.Rect(
                x - 2 * scale, y - 12 * scale, x + width + 2 * scale, y + 3 * scale
            )
            boxes.append(box)
            if i != 1:
                spans.append(
                    {
                        "id": str(i),
                        "source": "ocr",
                        "text": line,
                        "confidence": 0.99,
                        "box": list(box),
                    }
                )
        region = boxes[0] | boxes[1] | boxes[2]
        layout = [{"type": "text", "score": 0.96, "box": list(region)}]
        model = Mock()
        model.recognize.return_value = (content, 0.998)
        return page, spans, layout, model, boxes[1]

    def test_position_and_scale_do_not_control_admission(self):
        for factor, left, top in ((0.2, 12, 21), (1, 40, 70), (3, 81, 95), (1, 28, 13)):
            with self.subTest(scale=factor, left=left):
                pg, spans, layout, models, box = self.setup_rows(
                    factor, left=left, top=top
                )
                previous = [s.copy() for s in spans]
                issues = []
                supplement(pg, spans, layout, models, issues, [box, box])
                self.assertEqual(len(spans), 3)
                self.assertEqual(previous, spans[:2])
                self.assertEqual(spans[-1]["text"], models.recognize.return_value[0])
                self.assertEqual(spans[-1]["neighbor_ids"], ["0", "2"])
                self.assertEqual([r["code"] for r in issues], ["recovered_line"])

    def test_unicode_words_use_the_same_gate(self):
        for text in (
            "autre ligne complète",
            "Επόμενο κείμενο",
            "заполненная строка",
            "記録の内容",
            "تعليمات إضافية",
            "कृपया यहाँ पढ़ें",
        ):
            self.assertTrue(prose([(text, 0.99)] * 2))
        for text in (
            "Annual balance 109",
            "Catalog ²",
            "index + readings",
            "Area €",
            "x=extent",
            "Text ½",
            "β",
        ):
            self.assertFalse(prose([(text, 0.998)] * 2))
        self.assertFalse(prose([("Each word", 0.99), ("Eachword", 0.999)]))
        self.assertFalse(prose([("Category", 0.99), ("category", 0.999)]))
        self.assertFalse(prose([("Known phrase", 0.99), ("Known phrase", 0.6)]))

    def test_empty_rules_and_separate_columns_are_not_prose(self):
        for mode in ("blank", "rule", "columns", "stacked"):
            pg, spans, layout, models, box = self.setup_rows(fill=False)
            if mode == "rule":
                pg.draw_line((box.x0, box.y0 + 5), (box.x1, box.y0 + 5))
            if mode == "stacked":
                for offset in (6, 14):
                    pg.insert_text(
                        (box.x0 + 1, box.y0 + offset),
                        "Two substantial parallel text rows in one region",
                        fontsize=7,
                    )
            if mode == "columns":
                pg.insert_text((box.x0 + 1, box.y1 - 3), "Left side", fontsize=13)
                pg.insert_text((box.x1 - 58, box.y1 - 3), "Right side", fontsize=13)
            supplement(pg, spans, layout, models, [], [box])
            self.assertEqual(len(spans), 2)

    def test_context_is_required_and_cannot_be_built_from_rescued_lines(self):
        for change in (
            "no_layout",
            "weak",
            "repeated",
            "vertical",
            "blocked",
            "already",
            "column",
            "chain",
            "noise",
            "asymmetric",
            "formula",
        ):
            pg, spans, layout, models, box = self.setup_rows()
            if change == "no_layout":
                layout.clear()
            if change == "weak":
                layout[0]["score"] = 0.3
            if change == "repeated":
                layout.append(layout[0].copy())
            if change == "vertical":
                spans[0]["vertical"] = True
            if change == "blocked":
                layout.append({"type": "chart", "box": list(box), "score": 0.96})
            if change == "already":
                spans.append({"id": "duplicate", "box": list(box), "text": "Short"})
            if change == "column":
                spans[0]["box"][2] = box.x0 + box.width * 0.42
            if change == "chain":
                spans[0]["method"] = "det6_bridge"
            if change == "noise":
                spans[0]["confidence"] = 0.53
            if change == "asymmetric":
                spans[1]["box"][1] += 15
                spans[1]["box"][3] += 15
                layout[0]["box"][3] += 15
            if change == "formula":
                spans[0]["expr"] = "x+y"
            before = [s.copy() for s in spans]
            supplement(pg, spans, layout, models, [], [box])
            self.assertEqual(before, spans, change)

    def test_disagreement_across_views_blocks_insertion(self):
        pg, spans, layout, models, box = self.setup_rows()
        models.recognize.side_effect = [("Identical text", 0.99)] * 2 + [
            ("Other words", 0.99)
        ] * 2
        issues = []
        supplement(pg, spans, layout, models, issues, [box])
        self.assertEqual(len(spans), 2)
        self.assertTrue(
            any(i.get("reason") == "paragraph_disagreement" for i in issues)
        )

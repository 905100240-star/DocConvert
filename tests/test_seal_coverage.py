"""A table and an overlapping graphic have different evidence requirements."""

import unittest

import pymupdf as fitz

from flowdoc.content_guard import account


class LayerCoverageTests(unittest.TestCase):
    def probe(self, role="seal", clips=(), table=False, scale=1, line=False):
        with fitz.open() as doc:
            page = doc.new_page(width=300 * scale, height=300 * scale)

            def rect(left=0, right=1):
                return [
                    (90 + 120 * left) * scale,
                    90 * scale,
                    (90 + 120 * right) * scale,
                    210 * scale,
                ]

            if line:
                page.draw_line(
                    (90 * scale, 150 * scale), (210 * scale, 150 * scale), width=scale
                )
            else:
                page.draw_circle(
                    (150 * scale, 150 * scale),
                    48 * scale,
                    color=(0, 0.5, 0),
                    width=5 * scale,
                )
            blocks = []
            if clips:
                blocks.append(
                    {
                        "kind": "figure",
                        "box": rect(),
                        "clip_parts": [rect(*pair) for pair in clips],
                    }
                )
            if table:
                blocks.append({"kind": "table", "box": rect()})
            ir = {
                "number": 1,
                "source": [],
                "sections": [{"columns": [{"blocks": blocks}]}],
            }
            account(
                page,
                ir,
                [
                    {"role": role, "box": rect()},
                    {"role": "bitmap", "box": list(page.rect)},
                ],
                [],
            )
            cov = ir["coverage"]
            self.assertEqual(cov["regions"][1]["status"], "page_layer")
            return cov

    def test_graphic_on_table_is_independent(self):
        for role in ("seal", "chart", "image"):
            self.assertIn(role, self.probe(role, table=True)["unresolved"])
        self.assertIn("table", self.probe("table", [(0, 1)])["unresolved"])

    def test_cover_union_accounts_for_cutouts(self):
        for scale in (0.5, 2):
            cov = self.probe(clips=[(0, 0.45), (0.4, 1)], table=True, scale=scale)
            self.assertFalse(cov["unresolved"])
            self.assertEqual(cov["regions"][0]["status"], "figure")
            cov = self.probe(clips=[(0, 0.8), (0.2, 0.6)], table=True, scale=scale)
            self.assertIn("seal", cov["unresolved"])
            self.assertEqual(cov["regions"][0]["evidence"], "partial_graphic")

    def test_padding_and_rules(self):
        self.assertFalse(self.probe(clips=[(0.04, 0.96)])["unresolved"])
        self.assertNotIn("seal", self.probe(table=True, line=True)["unresolved"])

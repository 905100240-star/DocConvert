import unittest

import docx
from docx.oxml.ns import qn

from flowdoc.table_repair import joint_labels, reconcile
from flowdoc.table_verify import verify_data_tables
from flowdoc.write import emit


def words(boxes):
    return [
        dict(
            box=[x + (r - x) / 4, y + (b - y) / 4, r - (r - x) / 4, b - (b - y) / 4],
            text=str(i),
        )
        for i, (x, y, r, b) in enumerate(boxes)
    ]


class RepairTests(unittest.TestCase):
    def test_same_token_clipped_duplicate_preserves_merged_stub(self):
        for shift, scale in ((0, 1), (391, 0.1), (-89, 4)):
            boxes = [
                [shift + v * scale for v in b]
                for b in [
                    [0, 0, 50, 28],
                    [50, 0, 99, 14],
                    [50, 14, 99, 28],
                    [0, 28, 50, 42],
                    [50, 28, 99, 42],
                ]
            ]
            spans = words(boxes)
            small = boxes[0].copy()
            small[1] += 6 * scale
            trace = {}
            grid = reconcile(boxes + [small], spans, ([], []), trace)
            self.assertEqual(trace["clipped_duplicates"], 1)
            self.assertIn((0, 0, 2, 1), grid[2])
            # No blind suppression if the rival has a different payload.
            spans.extend(words([[shift, shift, shift + 50 * scale, shift + 4 * scale]]))
            self.assertIsNone(reconcile(boxes + [small], spans, ([], []), {}))

    def test_intersecting_alternative_partition_and_duplicates_declined(self):
        boxes = [[0, 0, 30, 20], [30, 0, 60, 20], [0, 20, 30, 40], [30, 20, 60, 40]]
        for rival in ([0, 0, 60, 20], [0, 0, 30, 40], boxes[0], [20, 0, 50, 40]):
            self.assertIsNone(reconcile(boxes + [rival], words(boxes), ([], []), {}))

    def test_local_rule_vetoes_clipped_parent_on_both_axes(self):
        boxes = [[0, 0, 30, 40], [30, 0, 60, 20], [30, 20, 60, 40]]
        for transpose in (False, True):
            raw = boxes + [[0, 20, 30, 40]]
            if transpose:
                raw = [[y, x, v, u] for x, y, u, v in raw]
            spans = words(raw[1:])
            rules = ([20], []) if transpose else ([], [20])
            self.assertIsNone(reconcile(raw, spans, rules, {}, lambda _: rules))
            self.assertTrue(reconcile(raw, spans, rules, {}, lambda _: ([], [])))

    def test_gap_requires_four_peers_and_an_observed_value(self):
        grid = [[x, y, x + 30, y + 12] for x in (0, 30, 60) for y in (0, 12, 24)]
        rest = grid[:4] + grid[5:]
        self.assertEqual(len(reconcile(rest, words(grid), ([], []), {})[2]), 9)
        self.assertIsNone(reconcile(rest, words(rest), ([], []), {}))
        self.assertIsNone(reconcile(grid[1:], words(grid), ([], []), {}))

    def test_jitter_does_not_create_intermediate_rows(self):
        boxes = [[0, 0, 30, 18], [30, 0, 60, 22], [0, 18, 30, 40], [30, 22, 60, 40]]
        self.assertEqual(reconcile(boxes, words(boxes), ([], []), {})[1], [0, 20, 40])
        self.assertIsNone(reconcile(boxes, words(boxes), ([], [18, 22]), {}))

    def test_shared_column_values_require_independent_evidence(self):
        grid = [(0, 0, 1, 2), (1, 0, 2, 1), (1, 1, 2, 2), (2, 0, 3, 1), (2, 1, 3, 2)]
        values = words([[0, 10, 80, 20], [0, 20, 80, 30]])
        args = ([0, 40, 80], [0, 10, 20, 30], grid)
        for extra in (
            dict(source="ocr"),
            dict(source="pdf", text="11 22"),
            dict(source="pdf", expr="x+y"),
        ):
            self.assertEqual(joint_labels(*args, [v | extra for v in values], []), grid)
        values = [v | dict(source="pdf") for v in values]
        self.assertEqual(len(joint_labels(*args, values, [])), 3)
        self.assertEqual(joint_labels(*args, values, [40]), grid)
        self.assertEqual(joint_labels(*args, values[:1], []), grid)
        self.assertEqual(
            joint_labels(*args, values + words([[0, 10, 15, 20]]), []), grid
        )

    def test_shared_line_and_crossing_fragment_required(self):
        grid = [(0, 0, 1, 2)] + [(i, j, i + 1, j + 1) for i in (1, 2) for j in range(2)]
        for scale in (0.5, 1, 4):
            args = (
                [x * scale for x in (0, 50, 100)],
                [y * scale for y in (0, 13, 26, 39)],
                grid,
            )
            group = [
                dict(
                    source="pdf",
                    native_line=(1, i),
                    text=t,
                    size=10 * scale,
                    box=[
                        x * scale,
                        (13 * i + 1) * scale,
                        u * scale,
                        (13 * i + 12) * scale,
                    ],
                )
                for i in (1, 2)
                for x, u, t in ((32, 44, "ab"), (44, 53, "γ"), (53, 68, "દ"))
            ]
            self.assertEqual(len(joint_labels(*args, group, [])), 3)
            self.assertEqual(joint_labels(*args, group, [50 * scale]), grid)
            group[2]["native_line"] = (2, 1)
            self.assertEqual(joint_labels(*args, group, []), grid)
            group[2]["native_line"] = (1, 1)
            group[2]["box"][0] += scale * 5
            self.assertEqual(joint_labels(*args, group, []), grid)


class ReadbackTests(unittest.TestCase):
    def fixture(self):
        table = dict(
            kind="table",
            widths=[55, 55, 55],
            heights=[22, 22],
            size=9,
            cells=[
                dict(r=0, c=0, rs=2, cs=1, text="µ\n中"),
                dict(r=0, c=1, rs=1, cs=2, text="12", expr="1^{2}"),
                dict(r=1, c=1, rs=1, cs=1, text="A"),
                dict(r=1, c=2, rs=1, cs=1, text="BC"),
            ],
        )
        panel = dict(kind="panel", widths=[30, 165], rows=[[[], [table]]])
        ir = dict(pages=[dict(sections=[dict(columns=[dict(blocks=[panel])])])])
        doc = docx.Document()
        emit(doc, None, panel, 250, 1, 1, 0)
        self.assertEqual(verify_data_tables(ir, doc._element), 1)
        return ir, doc._element

    def test_same_order_wrong_cells_rejected(self):
        ir, xml = self.fixture()
        a, b = list(xml.iter(qn("w:t")))[-2:]
        a.text, b.text = "AB", "C"
        with self.assertRaises(ValueError):
            verify_data_tables(ir, xml)

    def test_vertical_and_horizontal_merges_and_formula(self):
        for tag in ("w:vMerge", "w:gridSpan", "m:sup"):
            ir, xml = self.fixture()
            node = next(xml.iter(qn(tag)))
            if tag == "m:sup":
                node.tag = qn("m:sub")
            else:
                node.getparent().remove(node)
            with self.assertRaises(ValueError):
                verify_data_tables(ir, xml)

import unittest
from copy import deepcopy

from flowdoc.document_context import running_styles, consensus
from flowdoc.dual_axis import safe_axes, propose, restore


def sheet(n, scale=1.0):
    return dict(
        width=600 * scale,
        height=800 * scale,
        margins=[24 * scale] * 4,
        source=[
            dict(
                id="note",
                text=str(n),
                size=9 * scale,
                box=[290 * scale, 780 * scale, 310 * scale, 790 * scale],
            )
        ],
        number=n,
        scan=True,
        footer=str(n),
        footer_ids=["note"],
        scale=[1, 1],
        sections=[dict(columns=[dict(width=550 * scale, blocks=[])])],
    )


class ConsensusTests(unittest.TestCase):
    def test_native_json_for_numpy_geometry(self):
        import json
        import numpy as np
        from flowdoc.__main__ import json_scalar

        pages = [sheet(n) for n in range(3)]
        for p in pages:
            p["source"][0]["box"] = list(map(np.float64, p["source"][0]["box"]))
        self.assertEqual(running_styles(pages), 3)
        json.dumps(pages)
        for v in [np.int64(3), np.bool_(True), np.float32(1.25)]:
            self.assertEqual(json.loads(json.dumps(v, default=json_scalar)), v.item())
        with self.assertRaises(TypeError):
            json_scalar(object())

    def test_no_cross_page_copy(self):
        pages = [sheet(11), sheet(21, 1.5), sheet(35, 2)]
        texts = [p["footer"] for p in pages]
        self.assertEqual(running_styles(pages), 3)
        self.assertEqual(texts, [p["footer"] for p in pages])
        self.assertEqual(pages[1]["footer_style"]["size"], 13.5)
        self.assertEqual(pages[2]["footer_style"]["distance"], 20)

    def test_two_pages_and_vertical_do_not_qualify(self):
        pages = [sheet(n) for n in range(3)]
        self.assertEqual(running_styles(pages[:2]), 0)
        pages[1]["source"][0]["vertical"] = True
        self.assertEqual(running_styles(pages), 0)

    def test_changed_envelope_is_excluded(self):
        pages = [sheet(n) for n in range(4)]
        pages[2]["source"][0]["box"] = [290, 700, 310, 710]
        self.assertEqual(running_styles(pages), 3)
        self.assertNotIn("footer_style", pages[2])

    def test_heading_groups_by_relative_style(self):
        pages = [sheet(n) for n in range(3)]
        for p in pages:
            col = p["sections"][0]["columns"][0]
            col["blocks"] = [dict(kind="p", size=10, role="body") for _ in range(3)]
            col["blocks"].append(dict(kind="p", size=14, role="heading"))
        b = pages[-1]["sections"][0]["columns"][0]["blocks"][-1]
        b["size"] = 15
        self.assertEqual(consensus(pages), 1)
        self.assertEqual(b["size"], 14)
        b["size"] = 20
        self.assertEqual(consensus(pages), 0)
        self.assertEqual(b["size"], 20)


class NativeNotationTests(unittest.TestCase):
    def test_fraction_roundtrip_rejects_collisions(self):
        from flowdoc.regions import serializable_native

        self.assertTrue(serializable_native([dict(text="αβ3")], "[α/β^{3}]"))
        self.assertFalse(serializable_native([dict(text="[a+b]t")], "[[a+b]/t]"))
        self.assertFalse(serializable_native([dict(text="r[m/s]")], "r[m/s]"))
        self.assertTrue(serializable_native([dict(text="a[b]")], "a[b]"))


class AxisTests(unittest.TestCase):
    def test_zero_coverage_loss(self):
        self.assertFalse(safe_axes({1: (1, 1)}, {2: (0, 0)}))

    def test_outlier_is_not_hidden_by_improved_percentile(self):
        before = {i: (10, 10) for i in range(10)}
        for shift in ((0, 90), (90, 0)):
            after = {i: (0, 0) for i in before}
            after[0] = shift
            self.assertFalse(safe_axes(before, after))

    def test_hanging_indent_is_preserved(self):
        b = dict(indent=-3, size=12, offset=8)
        self.assertEqual(
            propose(dict(pages=[sheet(2)]), {(0, 0, 0, 1): (b, 150, -4, 0, 0)}), []
        )

    def test_local_regression_blocks_better_mean(self):
        before = {(1, 2, 1): (8, 9), (1, 3, 2): (3, 9)}
        after = {(1, 2, 1): (1, 3), (1, 3, 2): (5, 4)}
        self.assertFalse(safe_axes(before, after))
        after[1, 3, 2] = (2, 4)
        self.assertTrue(safe_axes(before, after))

    def test_multiband_reversible(self):
        pg = sheet(7)
        pg["sections"].append(deepcopy(pg["sections"][0]))
        b = dict(offset=7, size=12, indent=0)
        before = b.copy()
        edits = propose(dict(pages=[pg]), {(0, 1, 0, 1): (b, 230, 4, -8, 3)})
        self.assertEqual(b["offset"], 3)
        self.assertEqual(b["before"], 11)
        restore(edits)
        self.assertEqual(b, before)

    def test_ambiguous_shift_declined(self):
        b = dict(continuation=20, size=11, offset=3)
        self.assertEqual(
            propose(dict(pages=[sheet(2)]), {(0, 0, 0, 2): (b, 280, -3, 0, 0)}), []
        )

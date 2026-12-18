"""Only genuine merged subregions may bypass a failed centre test."""

import json
import unittest
from copy import deepcopy

from flowdoc.embedded_evidence import embedded_evidence


def fixture(token="Σβ", scale=1.0, end=False):
    def rect(x, y, u, v):
        return [a * scale + 70 for a in (x, y, u, v)]

    start = 90 if end else 0
    area = rect(start, 2, start + 10, 12)
    region = rect(start - 0.4, 1.7, start + 10.4, 12.3)
    child = dict(source="ocr", text=token, confidence=0.98, box=area)
    other = dict(
        id="peer",
        source="ocr",
        box=rect(0 if end else 20, 0, 80 if end else 100, 14),
        text="parent",
    )
    obj = dict(
        source="ocr",
        id="owner",
        text="parent" + token if end else token + "parent",
        box=rect(0, 0, 100, 14),
        initial=[other, dict(id="obs", **deepcopy(child))],
    )
    pg = dict(source=[obj], evidence={"extracted": {"obs": child, "peer": other}})
    return pg, region, [obj]


class EmbeddedEvidenceTests(unittest.TestCase):
    def test_relative_prefix_suffix_and_preserve_input(self):
        for size in (0.4, 1.0, 8):
            for token in ("短注", "Γ₀", "Rx", "③"):
                for end in (False, True):
                    args = fixture(token, size, end)
                    before = deepcopy(args)
                    result = embedded_evidence(*args)
                    self.assertEqual(result["edge"], "end" if end else "start")
                    self.assertEqual(result["child_id"], "obs")
                    self.assertEqual(result["owner_id"], "owner")
                    self.assertEqual(json.loads(json.dumps(result)), result)
                    self.assertEqual(args, before)

    def test_prefix_agreement_alone_does_not_certify_the_region(self):
        for replacement in ("(8)", "(8)He", "(8)HEAT", "(8)heat!", "(8)heaΤ"):
            pg, r, owned = fixture("(8)heat")
            if replacement == "(8)heat!":
                # Exact prefix but ambiguous repetition elsewhere in the parent.
                replacement += "(8)heat"
            owned[0]["text"] = replacement + "parent"
            self.assertIsNone(embedded_evidence(pg, r, owned))
        pg, r, owned = fixture()
        self.assertIsNone(embedded_evidence(pg, owned[0]["box"], owned))
        pg["evidence"]["extracted"]["obs"]["box"] = owned[0]["box"]
        self.assertIsNone(embedded_evidence(pg, r, owned))

    def test_ambiguous_or_excluded(self):
        pg, r, owned = fixture()
        self.assertIsNone(embedded_evidence(pg, r, []))
        pg["source"].append(dict(id="ambiguous", box=r))
        self.assertIsNone(embedded_evidence(pg, r, owned))
        pg, r, owned = fixture()
        pg["evidence"]["extracted"]["other"] = dict(text="ghost", box=r)
        self.assertIsNone(embedded_evidence(pg, r, owned))
        for change in (
            {"id": "lost"},
            {"box": [5, 6, 7, 8]},
            {"text": "conflict"},
            {"source": "pdf"},
            {"confidence": 0.7},
            {"vertical": True},
            {"rejected_reading": {"text": "uncertain"}},
        ):
            pg, r, owned = fixture()
            owned[0]["initial"][1].update(change)
            self.assertIsNone(embedded_evidence(pg, r, owned))
        for token in ("", "\ufffd", "\ue013", "   "):
            self.assertIsNone(embedded_evidence(*fixture(token)))

    def test_placement_and_lineage_conflicts(self):
        pg, r, owned = fixture()
        owned[0]["initial"][0]["box"] = [0, 70, 20, 85]
        self.assertIsNone(embedded_evidence(pg, r, owned))
        pg, r, owned = fixture()
        owned[0].pop("initial")
        self.assertIsNone(embedded_evidence(pg, r, owned))
        self.assertIsNone(embedded_evidence({}, r, owned))

"""Model-independent controls for the table value gate."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pymupdf as fitz

from flowdoc.cell_model import model_tables, reread_cell
from flowdoc.cell_values import value_checks
from flowdoc.evidence import preserves_values


def token(row, col, text, score=0.999):
    x, y = 12 + 54 * col, 5 + 24 * row
    return {
        "id": f"{row}_{col}",
        "text": text,
        "source": "ocr",
        "box": [x, y, x + 32, y + 12.8],
        "size": 11,
        "y": y + 10,
        "confidence": score,
    }


def marks(text):
    """Simulate only ink geometry, never infer glyph identity in the mock."""
    a = np.full((40, len(text) * 30, 3), 255, np.uint8)
    for i, ch in enumerate(text):
        x = i * 30 + 5
        if ch in ".٫":
            a[-8:, x + 4 : x + 12] = 0
        else:
            a[:, x : x + 20] = 0
    return a


class ValueChecks(unittest.TestCase):
    def run_case(
        self,
        old="Z",
        proposed="4",
        *,
        peers=("1", "7"),
        score=0.52,
        rec=None,
        rapid=None,
        ink=None,
        updated=None,
        extra=None,
        formula=None,
        enabled=True,
        ocr=True,
        target=1,
        clipped=False,
    ):
        self.models = Mock()
        self.models.recognize.side_effect = rec or [(proposed, 0.999)] * 2
        self.models.formula.return_value = (formula or proposed, 0.998)
        self.issues = []
        data = list(peers)
        data.insert(target, old)
        topo = []
        buckets = []
        for i, text in enumerate(data):
            for j in range(2):
                topo.append((i, j, i + 1, j + 1))
                group = [token(i, j, text if j else "8")]
                if (i, j) == (target, 1):
                    group[0].update(confidence=score, **(updated or {}))
                    if extra:
                        group.append(token(i, j, extra))
                buckets.append(([j * 54, i * 24, (j + 1) * 54, (i + 1) * 24], group))
        ink = marks(proposed) if ink is None else ink
        local = cv2.copyMakeBorder(
            ink, 0 if clipped else 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255,) * 3
        )
        with (
            patch("flowdoc.cell_values.raster", return_value=local),
            patch(
                "flowdoc.cell_values.line", side_effect=rapid or [(proposed, 0.999)] * 2
            ) as second,
        ):
            decisions = value_checks(
                SimpleNamespace(number=8),
                self.models,
                ocr if ocr else None,
                topo,
                buckets,
                self.issues,
                crop_ink=lambda *_: (ink, False, False, False),
                enabled=enabled,
            )
            self.second = second
        return decisions.get(target * 2 + 1)

    def test_neighbours_never_supply_the_value(self):
        for peers in (("1", "7"), ("3", "3")):
            change = self.run_case(peers=peers)
            self.assertEqual(change["text"], "4")
            self.assertEqual(change["cell_scores"], [[0.999, 0.999]] * 2)
            self.assertEqual(self.second.call_count, 2)
            self.assertEqual(self.models.recognize.call_count, 2)
            self.assertFalse(preserves_values("Z", change["text"]))

    def test_conflicts_and_unstable_reads(self):
        for kwargs in (
            {"rapid": [("4", 0.999), ("5", 0.999)]},
            {"rapid": [("4", 0.95)]},
            {
                "rec": [("4", 0.999), ("6", 0.999)],
                "rapid": [("4", 0.999), ("6", 0.999)],
            },
            {"rec": [("4", 0.999), ("4", 0.88)]},
            {"proposed": "Z"},
            {"proposed": "z"},
            {"proposed": "４"},
            {"clipped": True},
            {"ocr": False},
            {"enabled": False},
        ):
            self.assertIsNone(self.run_case(**kwargs), kwargs)
            issue = self.issues[0]
            self.assertEqual(issue["code"], "cell_value_review")
            self.assertEqual((issue["page"], issue["row"], issue["column"]), (9, 1, 1))
            self.assertEqual(issue["ids"], ["1_1"])
            self.assertEqual(issue["box"], [54, 24, 108, 48])

    def test_header_multiline_vertical_mixed_and_protected_values(self):
        for kwargs in (
            {"score": 0.96},
            {"updated": {"vertical": True}},
            {"updated": {"expr": "a+b"}},
            {"updated": {"source": "native"}},
            {"extra": "label"},
            {"target": 0},
            {"peers": ("1", "y")},
            {"peers": ("1", "7", "a")},
            {"peers": ("1", "７")},
            {"peers": ("1", "7.1")},
            {"peers": ("1", "08")},
        ):
            self.assertIsNone(self.run_case(**kwargs), kwargs)
            self.models.recognize.assert_not_called()
        for original in (
            "001",
            "425",
            "K2",
            "−4",
            "2/3",
            "3:5",
            "2'000",
            "1.3",
            "9%",
            "2²",
            "7\n8",
            "11 22",
            "V+1",
            "02’2",
        ):
            self.assertIsNone(self.run_case(original, peers=("12", "21")), original)
            self.models.recognize.assert_not_called()

    def test_separator_needs_visible_low_dot_and_no_extra_ink(self):
        args = ("3’4", "5.1")
        peers = ("3.5", "17.8")
        change = self.run_case(*args, peers=peers)
        self.assertEqual(change["text"], "5.1")
        self.assertFalse(preserves_values(*args))
        ink = marks(args[1])
        for image in (
            ink[::-1].copy(),
            marks("51"),
            marks("5.11"),
            np.vstack([ink, ink]),
        ):
            self.assertIsNone(self.run_case(*args, peers=peers, ink=image))
        for incompatible in (("3.5", "17.82"), ("3.5", "17,8")):
            self.assertIsNone(self.run_case(*args, peers=incompatible))
        self.assertIsNone(self.run_case("3’4", "5٫1", peers=peers))
        self.assertIsNone(self.run_case("3’4", "5.1", peers=peers, score=0.94))

    def test_serifs_and_roman_numerals_cannot_authorize_a_digit(self):
        for old in ("Ⅲ", "Ⅼ", "℉", "²", "①", "十"):
            self.assertIsNone(self.run_case(old, "1"))
            self.models.recognize.assert_not_called()
        serif = np.full((48, 25, 3), 255, np.uint8)
        serif[:, 10:14] = serif[:3, :14] = serif[-3:, :] = 0
        for candidate in (serif, serif[:, 10:14].copy()):
            self.assertIsNone(self.run_case("l", "1", ink=candidate))
            self.assertEqual(self.issues[0]["reason"], "ambiguous_stem")
            self.models.recognize.assert_not_called()

    def test_integer_requires_direction_and_formula_evidence(self):
        reads = [("6", 0.999), ("6", 0.999), ("9", 0.999)]
        for original, formula in (("6", "6"), ("9", "4")):
            self.assertIsNone(
                self.run_case(
                    "9",
                    "6",
                    peers=("12", "37"),
                    rec=[*reads[:2], (original, 0.999)],
                    formula=formula,
                )
            )
        self.assertIsNone(self.run_case("9", "6", peers=("4", "7"), rec=reads))
        change = self.run_case("9", "6", peers=("12", "37"), score=0.96, rec=reads)
        self.assertEqual(change["text"], "6")
        self.assertEqual(change["method"], "rec6+mfr+rapid")
        self.assertEqual(change["direction_score"], 0.999)

    def test_stacked_fraction_preserves_all_observed_digits(self):
        with (
            patch(
                "flowdoc.cell_model.crop_ink",
                return_value=(marks("1"), False, True, False),
            ),
            patch(
                "flowdoc.cell_model.infer_expr",
                return_value={"expr": "[3/4]", "votes": 2},
            ),
        ):
            self.assertEqual(
                reread_cell(None, None, None, [token(0, 0, "34", 0.5)])["text"], "34"
            )
            self.assertIsNone(reread_cell(None, None, None, [token(0, 0, "43", 0.5)]))

    def test_merged_row_tracks_original_ink_and_exclusive_ownership(self):
        with fitz.open() as doc:
            page = doc.new_page()
            xs = [0, 54, 108]
            ys = list(range(0, 145, 24))
            topo = sorted(
                [(i, 0, i + 1, 1) for i in range(6)]
                + [(i, 1, i + 2, 2) for i in range(0, 6, 2)]
            )
            spans = [token(i, 0, "30") for i in range(6)]
            original = token(2, 1, "Q", 0.56)
            spans.extend([token(0, 1, "2"), original, token(4, 1, "8")])
            tables, issues = [], []
            layout = [{"type": "table", "score": 0.98, "box": [0, 0, 108, 144]}]
            models = Mock()
            models.recognize.return_value = ("5", 0.999)
            ink = marks("5")
            with (
                patch(
                    "flowdoc.cell_model.propose_table",
                    return_value=("wired", [], (xs, ys, topo)),
                ),
                patch(
                    "flowdoc.cell_model.crop_ink",
                    return_value=(ink, False, False, False),
                ),
                patch(
                    "flowdoc.cell_values.raster",
                    return_value=np.pad(
                        ink, ((4, 4), (4, 4), (0, 0)), constant_values=255
                    ),
                ),
                patch("flowdoc.cell_values.line", return_value=("5", 0.998)),
            ):
                model_tables(
                    page, layout, spans, tables, [], models, issues, ocr=object()
                )
            cell = next(c for c in tables[0]["cells"] if c["r"] == 2 and c["c"] == 1)
            self.assertEqual((cell["text"], cell["rs"]), ("5", 2))
            self.assertEqual(spans[-1]["initial"], [original])
            self.assertEqual(spans[-1]["box"], original["box"])
            self.assertEqual(cell["ids"], [spans[-1]["id"]])
            self.assertNotIn(original, spans)
            self.assertCountEqual(tables[0]["ids"], [s["id"] for s in spans])
            self.assertEqual(issues[0]["code"], "cell_value_consensus")

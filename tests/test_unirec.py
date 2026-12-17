"""Offline Unit and integration guards for optional UniRec OCR."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pymupdf as fitz

from flowdoc.unirec import UniRec, check_files, pixels
from flowdoc.unirec_math import agrees_with_line, recover, split_line, verify_fractions


class UniRecTests(unittest.TestCase):
    def test_pixels(self):
        a = pixels(np.full((192, 3000, 3), 255, np.uint8))
        self.assertEqual(a.shape, (1, 3, 64, 960))
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.min(), 1)
        self.assertEqual(pixels(np.zeros((17, 35, 3), np.uint8)).max(), -1)

    def test_missing_files_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "UniRec"):
                check_files(Path(folder))

    def test_short_generation_requires_eos(self):
        reader = UniRec()
        enc, dec = Mock(), Mock()
        enc.run.return_value = [None, None]
        reader.sessions = enc, dec
        reader.tokens = {8: "x"}
        logits = np.zeros((1, 1, 10))
        logits[0, 0, 8] = 3
        dec.run.return_value = [logits] + [None] * 12
        self.assertEqual(
            reader.read(np.zeros((15, 80, 3), np.uint8), limit=1), ("", 0.0)
        )

    def test_merge_adjacent_givens_but_retain_chinese(self):
        parts = split_line(r"(2) 已知 \(c^{p}=8\)，\(c^{q}=3\)，求 \(c^{2p-q}\) 的值")
        self.assertEqual(
            [p["expr"] for p in parts if "expr" in p], ["c^{p}=8,c^{q}=3", "c^{2p-q}"]
        )
        text = "(2)已知cp=8,cq=3，求c2p-q的值"
        self.assertTrue(agrees_with_line(text, text, parts))
        for alt in (
            text.replace("8", "3"),
            text.replace("2p", "3p"),
            text.replace("已知", "如果"),
            text.replace("(2)", "(3)"),
        ):
            self.assertFalse(agrees_with_line(alt, text, parts))
            self.assertFalse(agrees_with_line(text, alt, parts))

    def test_no_new_operators(self):
        parts = split_line(r"\[(1)(4x^{3}+1)+x\]")
        self.assertFalse(agrees_with_line("(1)(4x³+1)÷x", "(1)(4x³+1)+x", parts))
        self.assertFalse(agrees_with_line("(1)(4x³+1)+x", "(1)(4x³+1)÷x", parts))

    def test_reject_incomplete_or_unsupported_latex(self):
        for t in (
            r"\(x^{2}",
            r"\(x^{2}+\)",
            r"\(\sqrt{x}+1\)",
            r"\(x^{2}\)<|unk|>",
            r"\(x^{2}\) 9",
        ):
            self.assertIsNone(split_line(t))

    def test_fraction_requires_both_digits_and_bar(self):
        parts = split_line(r"(2) 已知 \(x^{2}=\frac{8}{3}\)")
        model = Mock()
        model.recognize.side_effect = [("8", 0.99), ("5", 0.99)]
        with fitz.open() as d, patch("flowdoc.unirec_math.stacks") as bars:
            p = d.new_page()
            box = fitz.Rect(3, 3, 200, 23)
            bars.return_value = []
            self.assertIsNone(verify_fractions(p, box, parts, model))
            bars.return_value = [fitz.Rect(171, 5, 181, 21)]
            self.assertIsNone(verify_fractions(p, box, parts, model))
            self.assertEqual(model.recognize.call_count, 2)

    def test_no_change_when_disagreeing_or_protected(self):
        reader, model = Mock(), Mock()
        reader.read.side_effect = [
            (r"\[(1)y^{2}+4xy+x^{2}\]", 0.93),
            (r"\[(1)y^{2}+4xy+x^{3}\]", 0.95),
        ]
        item = dict(source="ocr", text="(1)y²+4xy+x²", box=[20, 20, 110, 32])
        before = item.copy()
        issues = []
        with fitz.open() as d:
            p = d.new_page()
            recover(
                p,
                [item],
                [dict(type="table", score=0.9, box=[10, 10, 130, 60])],
                reader,
                model,
                issues,
            )
            reader.read.assert_not_called()
            recover(p, [item], [], reader, model, issues)
        self.assertEqual(item, before)
        self.assertEqual(issues[0]["reason"], "unirec_disagreement")
        model.recognize.assert_not_called()

"""Independent Unicode, geometry and candidate-admission counterexamples."""

import unittest
from unittest.mock import Mock

import pymupdf as fitz

from flowdoc.math_segments import verified_segments
from flowdoc.unirec_math import recover, source_connectors, split_line
from flowdoc.verify_math import prose_tokens


class Segments(unittest.TestCase):
    def test_multilingual_spaced_runs(self):
        for lead, tail in [
            ("(9)  Évaluer ", " ensuite"),
            ("（7）導出", "の値"),
            ("(8) Déterminer ", " puis continuer"),
        ]:
            parts = prose_tokens(lead + "α² + β³" + tail)
            self.assertEqual(
                [p.get("expr") for p in parts], [None, "α^{2}+β^{3}", None]
            )
            self.assertEqual(parts[0]["text"], lead)
            self.assertEqual(parts[-1]["text"], tail)
        self.assertEqual(prose_tokens("P² − Q²")[0]["expr"], "P^{2}-Q^{2}")
        self.assertEqual(prose_tokens("(6) X¹² + Y²")[1]["expr"], "X^{12}+Y^{2}")

    def test_partly_flattened_runs_reach_optical_checks(self):
        for text in (
            "(7)u³+v4",
            "(6) D² − T12",
            "（8）導出γ7+κ²",
            "(5) (q+r)5 + t⁴",
        ):
            self.assertIsNone(prose_tokens(text), text)
        # Genuine exponents, coefficients and label-to-body adjacency are safe.
        self.assertIsNotNone(prose_tokens("(2)3(T² + U²)"))
        self.assertIsNotNone(prose_tokens("(4) D² − T¹²"))

    def test_quantities_and_fragments(self):
        for source in (
            "(3) 18 m² + 27 m²",
            "60m²=45",
            "(7) 42㎡",
            "(8) α+t=8,R=5",
            "Code¹ + RATE²",
            "(2) 部品 4 €",
            "(4) Q² + (z³",
        ):
            self.assertIsNone(prose_tokens(source), source)

    def test_reference_variable_is_literal(self):
        parts = split_line(r"(3) For \(k\) compute \(y^{3}+k\) now.")
        txt = "(3) For k compute y³+k now."
        restored = source_connectors(txt, parts)
        self.assertEqual([p["expr"] for p in restored if p.get("expr")], ["y^{3}+k"])
        self.assertEqual("".join(p["text"] for p in restored), txt.replace("³", "3"))
        self.assertIsNone(source_connectors(txt.replace(" k ", " K "), parts))
        self.assertIsNone(split_line(r"(3)\(\)"))
        self.assertIsNone(split_line(r"(3) \(k\)"))

    def test_local_rise_scale_and_conflicts(self):
        for scale in (0.5, 1, 3):
            transform = fitz.Matrix(scale, scale)
            box = fitz.Rect(0, 0, 40, 10) * transform
            base = fitz.Rect(1, 3, 9, 9) * transform
            power = fitz.Rect(11, 1, 17, 5) * transform
            flat = fitz.Rect(11, 2, 17, 8) * transform
            parts = [dict(expr="z^{4}+q", text="z4+q")]
            read = [("z4+q", 0.98, [0.125, 0.375, 0.625, 0.875])]

            def check(
                text,
                raised=power,
                proof=parts,
                parts=parts,
                read=read,
                base=base,
                box=box,
            ):
                return verified_segments(
                    text, parts, [(proof, 0.99)], read, [base, raised], box
                )

            raw = "(9)令z4+q，再考察β=+?"
            verified = check(raw)
            self.assertEqual("".join(v["text"] for v in verified), raw)
            self.assertEqual(verified[1]["expr"], "z^{4}+q")
            self.assertIsNone(check(raw, raised=flat))
            self.assertIsNone(check(raw, proof=[dict(expr="z4+q")]))
            for other in ("Z4+q", "z5+q", "z4-q", "z4+q-z4+q", "z4+q=6", "z4+q8"):
                self.assertIsNone(check(other))

    def test_rejected_decoder_keeps_ocr(self):
        item = dict(source="ocr", text="(7)v²+u²", box=[15, 40, 180, 55])
        for response, stage in [(("?", 0.99), "syntax"), (("", 0.0), "confidence")]:
            before = item.copy()
            model = Mock()
            model.read.return_value = response
            issues = []
            with fitz.open() as doc:
                recover(doc.new_page(), [item], [], model, Mock(), issues)
            self.assertEqual(item, before)
            self.assertEqual(issues[0]["stage"], stage)

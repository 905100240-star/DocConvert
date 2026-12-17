"""Cross-document invariants for local math selection and reconstruction."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pymupdf as fitz

from flowdoc.math_context import algebra_signal, line_region, sample
from flowdoc.unirec_math import source_connectors, split_line
from flowdoc.verify_math import prose_tokens
from flowdoc.vl_math import (
    ScanAdvisor,
    align_partners,
    division_candidate,
    panel_proof,
    system_read,
)


def item(n, x):
    return dict(
        source="ocr",
        id=str(n),
        text=f"({n})t+v",
        expr="t+v",
        size=10,
        box=[x, 30, x + 55, 40],
        math_evidence=[dict(model="paddle_vl")],
    )


class Structure(unittest.TestCase):
    def test_connectors_and_scripts(self):
        for left, right in [
            ("(7) Solve ", " for t"),
            ("（5）取", "计算"),
            ("(9) déduire ", "."),
            ("(4) 代入する ", "。"),
        ]:
            text = left + "z²+t²" + right
            self.assertTrue(algebra_signal(text))
            parts = prose_tokens(text)
            self.assertEqual((parts[0]["text"], parts[-1]["text"]), (left, right))
            self.assertEqual(parts[1]["expr"], "z^{2}+t^{2}")
        for t in (
            "(2) 计算费用",
            "（4）求面积 18㎡",
            "(7) Price -42,50 €",
            "(1) ID=55",
            "(5) 若变量为 x",
            "(8) SKU-12345",
        ):
            self.assertFalse(algebra_signal(t))
            self.assertIsNone(prose_tokens(t))
        self.assertTrue(algebra_signal("(6) u=4,v=14"))
        self.assertEqual(prose_tokens("(6)u²+v²")[0]["expr"], "(6)u^{2}+v^{2}")
        self.assertIsNone(prose_tokens("(9) a=2,b=7 and t=…"))

    def test_english_source_spaces_and_casing(self):
        parts = split_line(r"(4) Solve \(z^" + r"{2}+a^{2}\) for z.")
        source = "(4)  Solve   z²+a² for z."
        original = source_connectors(source, parts)
        self.assertEqual(
            "".join(p["text"] for p in original), "(4)  Solve   z2+a2 for z."
        )
        self.assertIsNone(source_connectors(source.replace("Solve", "Change"), parts))
        self.assertIsNone(source_connectors(source.replace("z²", "Z²"), parts))

    def test_system_and_protected_annotation(self):
        text = r"(8)\begin{cases}u+v&=7\\u-v&=3\end{cases}"
        self.assertEqual(system_read(text, "(8)")[0], ["u+v=7", "u-v=3"])
        for malformed in (
            text.replace("7", "7&7"),
            r"\[" + text,
            text.replace("=7", "=7+"),
        ):
            self.assertIsNone(system_read(malformed, "(8)"))
        tail = "(另解)"
        hit = [dict(text="(8)")]
        part = dict(label="(8)", trail=tail)
        self.assertIsNotNone(panel_proof(part, hit, text + tail, (text + tail, 0.99)))
        self.assertIsNone(
            panel_proof(
                dict(part, trail="(无解)"), hit, text + tail, (text + tail, 0.99)
            )
        )

    def test_operator_and_label_have_separate_evidence(self):
        body = "(z^{2}-y)÷t"
        s = dict(
            source="ocr",
            initial=[dict(text="(z²-y)÷t", box=[1, 2, 75, 15])],
            expr="(z^{2}-y)+t",
            verification=dict(
                candidates=[
                    dict(view="dark", score=0.98, scale=z, expr=body) for z in (4, 5)
                ],
                ocr=[("(z²-y)÷t", 0.99)] * 2,
            ),
        )
        self.assertEqual(division_candidate(s)[:2], ("", body))

    def test_invariant_crop(self):
        shapes = []
        for scale in (0.5, 1, 3):
            with fitz.open() as doc:
                page = doc.new_page(width=400 * scale, height=240 * scale)
                box = fitz.Rect(20, 30, 220, 50) * fitz.Matrix(scale, scale)
                page.draw_line(box.tl, box.br, width=scale)
                self.assertTrue(line_region(page, box))
                self.assertFalse(line_region(page, box + (-box.x0 - 1, 0, 0, 0)))
                img = sample(page, box)
                self.assertLess(img.min(), 200)
                shapes.append(img.shape)
        self.assertLessEqual(np.ptp(np.array(shapes), axis=0).max(), 1)

    def test_system_view_does_not_depend_on_fraction_text(self):
        with fitz.open() as doc, patch("flowdoc.vl_math.panels") as panels:
            page = doc.new_page()
            b = fitz.Rect(15, 20, 115, 56)
            page.draw_line(b.tl, b.br)
            part = dict(box=b, body_box=b, size=10, trail="", label="(8)")
            outputs = []
            for num in ("a+v", "(a+v)"):
                formula = r"(8)\begin{cases}\frac{" + num + r"}{9}=7\\u-v=3\end{cases}"
                hit = [dict(id="id", text="(8)")]
                panels.return_value = [(part, hit.copy())]
                adv = ScanAdvisor()
                adv.remaining = 1
                adv.model = Mock()
                adv.model.read.return_value = dict(text=formula, complete=True)
                uni = Mock()
                uni.read.return_value = (formula, 0.98)
                adv.systems(page, hit, None, uni, [])
                self.assertTrue(adv.logs[0]["accepted"])
                outputs.append(np.asarray(adv.model.read.call_args.args[0]))
            np.testing.assert_array_equal(*outputs)

    def test_clear_gap_and_unique_neighbor(self):
        for kind in ("table", "figure"):
            pair = [item(5, 0), item(6, 100)]
            align_partners(pair, [dict(kind=kind, box=[60, 32, 90, 38])])
            self.assertTrue(all("exercise_row" not in s for s in pair))
        for spans in (
            [item(5, 0), item(6, 100), item(7, 200)],
            [item(5, 0), item(5, 100)],
            [item(5, 0), item(9, 100)],
        ):
            align_partners(spans)
            self.assertTrue(all("exercise_row" not in s for s in spans))

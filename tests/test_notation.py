"""Synthetic checks for semantic notation independent of actual documents."""

import unittest
from unittest.mock import Mock

import numpy as np

from flowdoc.math_scan import infer_expr, normalize_latex


class Notation(unittest.TestCase):
    def test_script_runs(self):
        for raw, expected in [
            ("x²+y²=3", "x^{2}+y^{2}=3"),
            ("H₂O=2", "H_{2}O=2"),
            ("u₁²+v¹²=5", "u_{1}^{2}+v^{12}=5"),
            ("uⁿ+v=8", "u^{n}+v=8"),
        ]:
            self.assertEqual(normalize_latex(raw), expected)
        for invalid in ("a)(+1=2", "2×(3+[4)]", "²x+1=2", "3㎡+5", "z²₃+2"):
            self.assertIsNone(normalize_latex(invalid))

    def test_no_vote_against_complete_source(self):
        image = np.zeros((40, 160, 3), np.uint8)
        model = Mock()
        for old, new in [
            ("A-1=5", "B+1=5"),
            ("9÷3=3", "9×3=3"),
            ("x+12=3", "x+1.2=3"),
            ("x−45=2", "x+45=2"),
            ("x=5", "y=9"),
            ("x²+3=8", "x2+3=8"),
        ]:
            model.formula.return_value = (new, 0.999)
            self.assertIsNone(infer_expr(model, image, old))
        for old, new in [
            ("z+2=", "z+2="),
            ("z+?=4", "z+2=4"),
            ("x²+3=8", r"x^{2}+3=8"),
        ]:
            model.formula.return_value = (new, 0.999)
            self.assertEqual(infer_expr(model, image, old)["expr"], new)

"""Synthetic geometry and independent decoder votes. No PDF fixtures or weights."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pymupdf as fitz

from flowdoc.evidence import checkpoint, observe
from flowdoc.inline_tokens import _notation, _source_range, recover_inline_tokens
from flowdoc.plan import para
from flowdoc.quality import inspect_docx
from flowdoc.scan_alignment import split_line
from flowdoc.vl_math import ScanAdvisor
from flowdoc.write import compile_doc


def token_span(box, text, sid="row"):
    return {
        "id": sid,
        "source": "ocr",
        "text": text,
        "confidence": 0.95,
        "box": box,
        "size": 12,
        "y": box[3] - 2,
    }


def detector(box):
    return {"type": "inline_formula", "box": box, "score": 0.91}


def draw(page, box, position):
    left, top, right, bottom = box
    w, h = right - left, bottom - top

    def glyph(x, y, a, b):
        page.draw_rect(
            [left + w * x, top + h * y, left + w * a, top + h * b],
            color=None,
            fill=(0, 0, 0),
        )

    glyph(0.12, 0.18, 0.52, 0.82)
    if position in {"degree", "percent"}:
        page.draw_circle((left + w * 0.7, top + h * 0.26), h * 0.13, width=h * 0.035)
        if position == "percent":
            page.draw_line(
                (left + w * 0.55, top + h * 0.95),
                (left + w * 0.85, top + h * 0.4),
                width=h * 0.055,
            )
    elif position == "sub":
        glyph(0.62, 0.55, 0.82, 0.95)
    elif position == "sup":
        glyph(0.62, 0.05, 0.82, 0.45)
    else:
        glyph(0.62, 0.18, 0.82, 0.82)


def run_case(
    original="Z",
    expr="Z_{7}",
    second="Z_{7}",
    rec="Z7",
    shape="sub",
    side=20,
    row=None,
    advisor=None,
    prior=None,
):
    with fitz.open() as doc:
        page = doc.new_page()
        box = [30, 55, 30 + side, 55 + side]
        draw(page, box, shape)
        items = [token_span(box, original)]
        if prior:
            items[0]["rejected_reading"] = {"text": prior, "score": 0.98}
        models, extra = Mock(), Mock()
        models.formula.return_value = expr, 0.99
        extra.read.return_value = second, 0.96
        models.recognize_positions.side_effect = [
            (rec, 0.99, [0.3, 0.72]),
            (row or rec, 0.97, [0.3, 0.72]),
        ]
        stats = recover_inline_tokens(
            page,
            [detector(box)],
            items,
            models,
            [],
            extra if second else None,
            advisor=advisor,
        )
        return stats, items[0]


class InlineTokenTests(unittest.TestCase):
    def test_each_script_needs_ink_and_matching_edge(self):
        from flowdoc.inference import raster
        from flowdoc.inline_tokens import _geometry

        self.assertIsNone(_notation("K_{1})"))
        with fitz.open() as pdf:
            p = pdf.new_page()
            rect = [30, 45, 90, 105]
            draw(p, rect, "sub")
            self.assertFalse(_geometry(raster(p, rect), "A_{28}", [0.32, 0.74, 0.94]))

    def test_budget_and_blank_crops(self):
        from flowdoc.inline_tokens import MAX_TOKEN_CROPS

        with fitz.open() as pdf:
            page = pdf.new_page()
            spans = []
            regions = []
            for i in range(MAX_TOKEN_CROPS + 2):
                x, y = (i % 6) * 30, (i // 6) * 30
                b = [x, y, x + 20, y + 20]
                if i:
                    draw(page, b, "sub")
                spans.append(token_span(b, "x", str(i)))
                regions.append(detector(b))
            reader = Mock()
            reader.formula.return_value = ("", 0.0)
            issues = []
            report = recover_inline_tokens(page, regions, spans, reader, issues)
            self.assertEqual(report["rejected"]["budget"], 1)
            self.assertEqual(report["rejected"]["no_clear_ink"], 1)
            self.assertEqual(reader.formula.call_count, MAX_TOKEN_CROPS)
            self.assertEqual(issues[0]["code"], "coverage_limit")

    def test_numeric_scripts_preserve_source_evidence_at_multiple_scales(self):
        for side in (7, 19, 75):
            result, s = run_case(side=side)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["calls"], {"rec6": 2, "mfr": 1, "unirec": 1})
            self.assertEqual(s["text"], "Z7")
            self.assertEqual(s["initial"][0]["text"], "Z")
            self.assertEqual(s["parts"], [{"text": "Z7", "expr": "Z_{7}"}])
            self.assertEqual(s["inline_tokens"][0]["range"], [0, 1])
            self.assertEqual(s["math_evidence"][0]["model"], "mfr")

    def test_independent_vote_needed_for_additions_only(self):
        stats, s = run_case(second=None)
        self.assertEqual(s["text"], "Z")
        self.assertEqual(stats["rejected"], {"missing_witness": 1})
        stats, s = run_case(original="Z7", second=None)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(s["parts"][0]["expr"], "Z_{7}")

    def test_contradictions_never_override_a_reading(self):
        for args, reason in [
            ({"original": "Z9"}, "source_conflict"),
            ({"original": "Z⁷"}, "source_conflict"),
            ({"shape": "baseline"}, "ink_disagreement"),
            ({"shape": "sup"}, "ink_disagreement"),
            ({"second": "Z^{7}"}, "decoder_disagreement"),
            ({"row": "Z8"}, "line_disagreement"),
            ({"prior": "Z9"}, "prior_conflict"),
            ({"rec": "Z⁷"}, "crop_disagreement"),
        ]:
            with self.subTest(args=args):
                result, s = run_case(**args)
                self.assertEqual(result["review"][0]["reason"], reason)
                self.assertEqual(result["review"][0]["box"], s["box"])
                self.assertNotIn("parts", s)
                self.assertEqual(s["text"], args.get("original", "Z"))

    def test_units_need_physical_loop_and_preserved_quantity(self):
        result, s = run_case("8F", r"8^{\circ}\mathrm{F}", "8℉", "8℉", "degree")
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(s["parts"], [{"text": "8°F"}])
        for original, shape in [
            ("8%", "degree"),
            ("8C", "degree"),
            ("8F", "sup"),
            ("8F", "percent"),
        ]:
            result, s = run_case(original, "8°F", "8℉", "8℉", shape)
            self.assertEqual(result["accepted"], 0)
            self.assertEqual(s["text"], original)

    def test_unsafe_tokens_and_ambiguous_context(self):
        expr = _notation(r"\[ j_{5}\!=\!6.8 \times 10^{-9} \]")
        self.assertEqual(expr, "j_{5}=6.8×10^{-9}")
        self.assertEqual(_source_range("値j=6.8×10-9。", expr, "値", "。"), (1, 11))
        for old in ("j=6.8×109", "j=6.8×10", "j=6.8x10-9", "j=6.8×10+9"):
            self.assertIsNone(_source_range(old, expr, "", ""))
        self.assertIsNone(_source_range(" a a ", "a_{8}", " ", " "))
        self.assertIsNone(_source_range(" a a9 ", "a_{8}", " a ", " "))
        self.assertIsNone(_source_range("9.2", "2°", "9.", ""))
        self.assertIsNone(_source_range("x7k", "x_{7}", "", "k"))
        for unsafe in (r"\input{z}", r"\frac{a}{b}", r"k_{3}^{2}", "a_{2}\nb", "x_{}"):
            self.assertIsNone(_notation(unsafe))

    def test_vl_opinion_is_advisory_even_when_it_agrees(self):
        for kwargs in ({"second": "Z7"}, {"row": "Z8"}):
            baseline, original = run_case(**kwargs)
            for answer, complete in [
                (r"\[Z_{7}\]", True),
                ("Z_{8}", True),
                ("Z_{7}", False),
            ]:
                adv = ScanAdvisor()
                adv.remaining = 1
                adv.model = Mock(init_s=0)
                adv.model.read.return_value = {"text": answer, "complete": complete}
                stats, s = run_case(**kwargs, advisor=adv)
                self.assertEqual(s, original)
                self.assertEqual(stats["accepted"], 0)
                self.assertEqual(stats["rejected"], baseline["rejected"])
                self.assertEqual(stats["calls"], {**baseline["calls"], "paddle_vl": 1})
                self.assertEqual(adv.summary()["accepted"], 0)
                self.assertEqual(adv.model.read.call_args.kwargs["limit"], 24)
                advice = stats["review"][0]
                if complete and answer == r"\[Z_{7}\]":
                    self.assertEqual(advice["suggestion"], "Z_{7}")
                else:
                    self.assertNotIn("suggestion", advice)

    def test_vl_budget_never_spent_on_weak_or_uncontested_reads(self):
        for kwargs in (
            {},
            {"second": None},
            {"second": ""},
            {"shape": "baseline"},
            {"second": r"\unknown{z}"},
            {"rec": "Z9"},
            {"original": "Z4"},
        ):
            adv = ScanAdvisor()
            adv.remaining = 4
            adv.model = Mock()
            run_case(**kwargs, advisor=adv)
            adv.model.read.assert_not_called()
        with fitz.open() as doc:
            adv = ScanAdvisor()
            adv.model = Mock(init_s=0)
            adv.model.read.return_value = {"text": "Z_{7}", "complete": True}
            for remaining in (0, 3, 2, 4):
                page = doc.new_page()
                adv.remaining = remaining
                for _ in range(2):
                    adv.inline_opinion(page, [10, 10, 30, 30])
            self.assertEqual(adv.model.read.call_count, 2)
            self.assertEqual([r["page"] for r in adv.logs], [2, 3])

    def test_optional_vl_failure_cannot_disable_primary_recognition(self):
        with fitz.open() as doc:
            adv = ScanAdvisor()
            adv.model = Mock(init_s=0)
            adv.model.read.side_effect = [
                RuntimeError(),
                {"text": "y", "complete": True},
            ]
            adv.remaining = 4
            page = doc.new_page()
            box = [10, 10, 30, 30]
            _, record = adv.inline_opinion(page, box)
            self.assertEqual(record["reason"], "vl_unavailable")
            self.assertFalse(adv.failed)
            page = doc.new_page()
            self.assertIsNone(adv.inline_opinion(page, box))
            self.assertEqual(adv.read(page, box, "formula", "system")[0], "y")
            self.assertEqual(adv.model.read.call_args.kwargs["limit"], 124)

    def test_overlaps_columns_and_protected_areas_do_not_run_models(self):
        with fitz.open() as doc:
            page = doc.new_page()
            box = [50, 80, 90, 110]
            another = token_span([60, 107, 110, 140], "V", "below")
            for others, layout in [
                ([another], []),
                ([], [detector(box)]),
                *[
                    ([], [{"type": role, "box": box}])
                    for role in ("table", "chart", "image", "display_formula", "seal")
                ],
            ]:
                items = [token_span(box, "k4"), *others]
                result = recover_inline_tokens(
                    page, [detector(box), *layout], items, None, []
                )
                self.assertEqual(result["accepted"], 0)
                self.assertEqual(sum(result["calls"].values()), 0)
                self.assertNotIn("parts", items[0])

    def test_multiple_tokens_one_row_roundtrip_omml_and_ownership(self):
        with fitz.open() as doc, tempfile.TemporaryDirectory() as tmp:
            page = doc.new_page()
            left, right = [100, 50, 120, 70], [160, 50, 180, 70]
            draw(page, left, "sub")
            draw(page, right, "sup")
            items = [
                token_span([30, 50, 55, 70], "ID", "label"),
                token_span([100, 50, 180, 70], "D / a8"),
            ]
            raw = observe(items)
            evidence = {"current": raw, "changes": []}
            models, extra = Mock(), Mock()
            models.formula.side_effect = extra.read.side_effect = [
                ("D_{6}", 0.99),
                ("a^{8}", 0.99),
            ]
            models.recognize_positions.side_effect = [
                ("D6", 0.99, [0.3, 0.72]),
                ("D6 / a8", 0.99, [0.08, 0.18, 0.3, 0.5, 0.65, 0.82, 0.93]),
                ("a8", 0.99, [0.3, 0.72]),
            ]
            stats = recover_inline_tokens(
                page, [detector(left), detector(right)], items, models, [], extra
            )
            self.assertEqual(stats["accepted"], 2)
            self.assertEqual(stats["calls"]["rec6"], 3)
            checkpoint(evidence, "inline_tokens", items)
            self.assertEqual(
                evidence["changes"][0]["updated"]["row"]["text"], "D6 / a8"
            )
            self.assertEqual(raw["row"]["text"], "D / a8")
            b = para([items], 480, 25, 12)
            self.assertTrue("".join(r["text"] for r in b["runs"]).startswith("ID "))
            b = split_line(b, {s["id"]: s for s in items}, 12, 480)
            pg = {
                "number": 1,
                "source": items,
                "aligned": True,
                "scan": True,
                "width": 595,
                "height": 842,
                "margins": [25] * 4,
                "footer": "",
                "footer_ids": [],
                "sections": [{"gap": 0, "columns": [{"width": 480, "blocks": [b]}]}],
            }
            ir = {"pages": [pg]}
            path = Path(tmp) / "tokens.docx"
            compile_doc(doc, ir, path)
            self.assertEqual(inspect_docx(path, ir)["math"], 2)
            with zipfile.ZipFile(path) as z:
                body = z.read("word/document.xml")
                self.assertIn(b"<m:sSub>", body)
                self.assertIn(b"<m:sSup>", body)

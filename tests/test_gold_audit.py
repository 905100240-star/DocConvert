import io
import json
import random
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import docx
from docx.oxml.ns import nsmap

from tools.gold_audit import audit, lcs_length, main


def baseline_lcs(a, b):
    row = [0] * (len(a) + 1)
    for item in b:
        prev, row = row, [0]
        for i, token in enumerate(a):
            row.append(prev[i] + 1 if item == token else max(prev[i + 1], row[-1]))
    return row[-1]


class BodyMetrics(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def fixture(self, name, xml, strict=False):
        path = self.folder / (name + ".docx")
        namespaces = {key: nsmap[key] for key in ("w", "m", "wp")}
        if strict:
            namespaces.update(
                w="http://purl.oclc.org/ooxml/wordprocessingml/main",
                m="http://purl.oclc.org/ooxml/officeDocument/math",
                wp="http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing",
            )
        namespaces["mc"] = "http://schemas.openxmlformats.org/markup-compatibility/2006"
        attrs = " ".join(f'xmlns:{k}="{v}"' for k, v in namespaces.items())
        root = f"<w:document {attrs}><w:body>{xml}</w:body></w:document>"
        with ZipFile(path, "w") as z:
            z.writestr("word/document.xml", root)
            z.writestr("word/header1.xml", root)
        return path

    def text(self, name, value):
        return self.fixture(name, f"<w:p><w:r><w:t>{value}</w:t></w:r></w:p>")

    def test_bit_parallel_matches_independent_dynamic_program(self):
        rng = random.Random(12)
        for _ in range(80):
            a = rng.choices("AB甲乙", k=rng.randrange(40))
            b = rng.choices("AB甲乙", k=rng.randrange(40))
            self.assertEqual(lcs_length(a, b), baseline_lcs(a, b))

    def test_moved_and_duplicate_text_is_not_extra_coverage(self):
        a = self.text("one", "甲乙丙丁")
        b = self.text("two", "丙丁甲乙乙")
        metrics = audit(a, b)["ordered"]["han"]
        self.assertEqual(metrics["matched_in_order"], 2)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["precision"], 0.4)

    def test_normalization_retains_math_signs_case_and_indices(self):
        a = self.text("one", "Ｆ １。 “甲”")
        b = self.text("two", 'F1."甲"')
        scores = audit(a, b)["ordered"]
        self.assertEqual(scores["normalized"]["recall"], 1)
        self.assertLess(scores["strict"]["recall"], 1)
        a = self.text("one", "Q−²１２")
        b = self.text("two", "q+212")
        scores = audit(a, b)["ordered"]
        self.assertEqual(scores["normalized"]["matched_in_order"], 2)
        self.assertEqual(scores["decimal_digits"]["reference"], 2)
        self.assertIsNone(scores["han"]["recall"])

    def test_reading_order_and_numeric_boundaries(self):
        table = """
        <w:tbl><w:tr>
          <w:tc><w:p><w:r><w:t>1</w:t></w:r><w:r><w:t>2</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><m:oMath><m:f>
             <m:num><m:r><m:t>3</m:t></m:r></m:num>
             <m:den><m:r><m:t>4</m:t></m:r></m:den>
          </m:f></m:oMath></w:p></w:tc>
        </w:tr></w:tbl>
        """
        intro = "<w:p><w:r><w:t>語</w:t></w:r></w:p>"
        tail = "<w:p><w:r><w:t>5</w:t><w:tab/><w:t>6</w:t></w:r></w:p>"
        a = self.fixture("one", intro + table + tail, strict=True)
        b = self.text("two", "語 12 3 4 5 6")
        report = audit(a, b)
        self.assertEqual(report["ordered"]["strict"]["recall"], 1)
        self.assertEqual(report["ordered"]["digit_runs"]["matched_in_order"], 5)
        for k, n in {
            "tables": 1,
            "xml_cells": 2,
            "math": 1,
            "fractions": 1,
            "paragraphs": 4,
        }.items():
            self.assertEqual(report["reference"][k], n)
        self.assertEqual(report["candidate"]["fractions"], 0)
        c = self.text("three", "語123456")
        self.assertEqual(audit(a, c)["ordered"]["digit_runs"]["matched_in_order"], 0)

    def test_skip_hidden_and_legacy_duplicates(self):
        a = self.fixture(
            "one",
            """
          <w:p>
          <w:r><w:rPr><w:vanish/></w:rPr><w:t>hidden</w:t></w:r>
          <w:del><w:r><w:t>gone</w:t></w:r></w:del>
          <w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>kept</w:t></w:r>
          <mc:AlternateContent>
            <mc:Choice><w:drawing><wp:anchor><w:txbxContent><w:p><w:r><w:t>box</w:t></w:r></w:p></w:txbxContent></wp:anchor></w:drawing></mc:Choice>
            <mc:Fallback><w:pict/></mc:Fallback>
          </mc:AlternateContent>
          </w:p>""",
            strict=True,
        )
        report = audit(a, self.text("two", "kept"))
        self.assertEqual(report["ordered"]["strict"]["recall"], 1)
        self.assertEqual(report["reference"]["textboxes"], 1)
        self.assertEqual(report["reference"]["anchored_drawings"], 1)
        self.assertEqual(report["reference"]["vml_pictures"], 0)

    def test_section_break_after_content_and_pictures_only(self):
        a = self.fixture(
            "one",
            """
          <w:p><w:pPr><w:sectPr/></w:pPr><w:r><w:t>head</w:t></w:r></w:p>
          <w:p><w:r><w:drawing><wp:inline/></w:drawing></w:r></w:p>
          <w:sectPr/>""",
        )
        b = self.text("two", "head")
        report = audit(a, b)
        self.assertEqual(report["reference"]["total_sections"], 2)
        self.assertEqual(report["reference"]["compared_sections"][-1]["chars"], 0)
        self.assertEqual(report["reference"]["inline_drawings"], 1)
        self.assertEqual(audit(a, b, reference_sections=1)["reference"]["drawings"], 0)
        self.assertEqual(report["ordered"]["strict"]["matched_in_order"], 4)
        with self.assertRaises(ValueError):
            audit(a, b, candidate_sections=2)
        with self.assertRaises(ValueError):
            audit(a, b, reference_sections=0)
        empty = self.fixture("empty", "<w:sectPr/>")
        self.assertIsNone(audit(a, empty)["ordered"]["normalized"]["precision"])
        self.assertIsNone(audit(empty, empty)["ordered"]["strict"]["recall"])

    def test_cli_emits_counts_only_and_preserves_inputs(self):
        source = self.folder / "input.docx"
        d = docx.Document()
        d.add_paragraph("private data")
        d.add_section()
        d.add_paragraph("after")
        d.save(source)
        dest = self.folder / "audit" / "pair.json"
        args = [
            "gold_audit",
            str(source),
            str(source),
            "--candidate-sections",
            "1",
            "--out",
        ]
        with patch.object(sys, "argv", args + [str(dest)]):
            main()
        text = dest.read_text("utf8")
        self.assertNotIn("private", text)
        self.assertNotIn(str(source.name), text)
        data = json.loads(text)
        self.assertEqual(data["ordered"]["strict"]["unmatched_reference"], 5)
        original = source.read_bytes()
        with (
            patch.object(sys, "argv", args + [str(source)]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertEqual(original, source.read_bytes())

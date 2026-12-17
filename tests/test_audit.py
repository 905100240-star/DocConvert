"""Scope of these checks is explicit source references and paired-report integrity.

A passing scan cannot detect a document-specific regex or an indirect identifier.
Such branches still need review and negative examples.
"""

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools.generalization_audit import M, W, compare, sha

ROOT = Path(__file__).resolve().parents[1]


def runtime_files():
    return [ROOT / "app.py", *sorted((ROOT / "flowdoc").rglob("*.py"))]


def match_key(node):
    if isinstance(node, ast.Name):
        return node.id in {
            "page_number",
            "page_no",
            "pageno",
            "page_num",
            "sha256",
            "sha",
            "filename",
            "fontname",
            "font_name",
        }
    if isinstance(node, ast.Attribute):
        if (
            node.attr == "name"
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        ):
            return False
        return node.attr in {
            "name",
            "stem",
            "filename",
            "fontname",
            "font_name",
            "number",
        }
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return node.slice.value in {"font", "fontname", "number", "sha256"}
    return False


def literal(node):
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (str, int)) and not isinstance(node.value, bool)
    return isinstance(node, (ast.Set, ast.Tuple, ast.List)) and any(
        literal(i) for i in node.elts
    )


def problems(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names]
            )
            if any(
                name.split(".")[0] in {"tests", "tools", "profiles"} for name in names
            ):
                yield node.lineno
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"[\w-]\.(?:pdf|docx)$", node.value, re.I) and not re.search(
                r"\.(?:pdf|docx)\s", node.value, re.I
            ):
                yield node.lineno
        elif isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) and (
                    (match_key(left) and literal(right))
                    or (literal(left) and match_key(right))
                ):
                    yield node.lineno
                left = right


class RuntimeBoundaries(unittest.TestCase):
    def test_no_direct_sample_switch_or_benchmark_import(self):
        findings = []
        for path in runtime_files():
            tree = ast.parse(path.read_text(encoding="utf8"))
            findings.extend((path.name, n) for n in problems(tree))
        self.assertEqual(findings, [])

    def test_detects_direct_identifiers(self):
        for example in (
            "page.number == 12",
            "'Example' == s['font']",
            "src.stem in ('file1','file2')",
            "sha256 == 'digest'",
            "from tools import results",
            "file='example.pdf'",
        ):
            self.assertEqual(list(problems(ast.parse(example))), [1])
        self.assertEqual(
            list(problems(ast.parse("sha != expected_sha or os.name != 'nt'"))), []
        )


class PairedAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        src = self.base / "src" / "case.pdf"
        src.parent.mkdir()
        src.write_bytes(b"fixture")
        self.item = dict(
            key="case", sha256_input=sha(src), sha256_source="source", first=2, last=2
        )
        (self.base / "manifest.json").write_text(
            json.dumps([self.item]), encoding="utf8"
        )
        for ver, body in [("v8", "xy"), ("v81", "yx")]:
            path = self.base / ver
            path.mkdir()
            self.ir = dict(
                sha256=sha(src),
                review=None,
                pages=[dict(scan=False, sections=[])],
                quality=dict(ir_readback="ok"),
                specialist_calls={},
                paddle_vl=dict(calls=0, accepted=0, failed=False),
            )
            (path / "case.json").write_text(json.dumps(self.ir), encoding="utf8")
            (path / "case.run").write_text('{"returncode":0}', encoding="utf8")
            with ZipFile(path / "case.docx", "w") as target:
                target.writestr(
                    "word/document.xml",
                    f'<w:document xmlns:w="{W[1:-1]}" xmlns:m="{M[1:-1]}"><w:t>{body}</w:t></w:document>',
                )

    def test_reordering_survives_character_count_check(self):
        row = compare(self.base)["results"][0]
        self.assertEqual(row["missing_chars"], 0)
        self.assertIn("text", row["changed"])

    def test_unpaired_or_reviewed_runs_are_rejected(self):
        for changes in [dict(review="manual"), dict(sha256="other"), dict(pages=[])]:
            (self.base / "v81" / "case.json").write_text(
                json.dumps({**self.ir, **changes}), encoding="utf8"
            )
            with self.assertRaises(ValueError):
                compare(self.base)


if __name__ == "__main__":
    unittest.main()

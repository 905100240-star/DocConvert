"""Read-only checks of released Word bodies, without access to converter settings."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree as ET

from .algebra_benchmark import TRUTH, score_file
from .compare import compare
from .scan_benchmark import EXTRA_TARGETS, TARGETS, score


def inspect_word(path):
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError(f"Damaged document: {path}")
        body = ET.fromstring(z.read("word/document.xml"))
    return {
        name: sum(1 for _ in body.iter(qn(tag)))
        for name, tag in {
            "paragraphs": "w:p",
            "tables_including_layout": "w:tbl",
            "drawings": "w:drawing",
            "textboxes": "w:txbxContent",
            "equations": "m:oMath",
            "fractions": "m:f",
            "superscripts": "m:sSup",
            "subscripts": "m:sSub",
            "systems": "m:eqArr",
        }.items()
    }


def run(folder, references=None):
    """The external references (if any) are used only for reporting."""
    docs = {
        p.stem: p for p in sorted(folder.glob("*.docx")) if not p.name.startswith("~$")
    }
    if not docs:
        raise ValueError(f"No DOCX files in {folder}")
    results = {k: inspect_word(p) for k, p in docs.items()}
    exams = {}
    for group, targets in [("core", TARGETS), ("extra", EXTRA_TARGETS)]:
        for name in targets.keys() & docs.keys():
            exams[f"{name}_{group}"] = score(folder, name, extra=group == "extra")
    algebra = {k: score_file(p) for k, p in docs.items() if k in TRUTH}
    similarity = {}
    for name, path in (references or {}).items():
        if name not in docs:
            continue
        metric = compare(path, [docs[name]])
        similarity[name] = {
            "reference": metric["reference"],
            "output": metric[str(docs[name])],
        }
    return dict(
        documents=results,
        scan_checks=dict(sorted(exams.items())),
        scan_hits=sum(r["exact_omml"] for r in exams.values()),
        scan_targets=sum(r["expected"] for r in exams.values()),
        algebra=algebra,
        reference_comparison=similarity,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    for key in ["exam", "paper", "journal"]:
        cli.add_argument("--" + key, type=Path)
    args = cli.parse_args()
    refs = {
        k: getattr(args, k) for k in ["exam", "paper", "journal"] if getattr(args, k)
    }
    print(
        json.dumps(
            {str(f): run(f, refs) for f in args.folders}, indent=2, ensure_ascii=False
        )
    )

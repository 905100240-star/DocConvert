"""Offline comparison of Word document bodies only. No input is used by the converter."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile
from lxml import etree as ET
from docx.oxml.ns import qn


def stats(path):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    names = {qn("w:t"), qn("m:t")}
    text = unicodedata.normalize(
        "NFKC", "".join(n.text or "" for n in root.iter() if n.tag in names)
    )
    text = "".join(c.casefold() for c in text if c.isalnum())
    counts = {
        name: sum(1 for _ in root.iter(qn(tag)))
        for name, tag in [
            ("p", "w:p"),
            ("tables", "w:tbl"),
            ("images", "w:drawing"),
            ("math", "m:oMath"),
            ("boxes", "w:txbxContent"),
        ]
    }
    return counts, Counter(text[i : i + 4] for i in range(len(text) - 3))


def compare(ref, paths):
    counts, base = stats(ref)
    result = {"reference": counts}
    for path in paths:
        info, tokens = stats(path)
        matched = sum((tokens & base).values())
        info["char4_f1"] = round(
            200 * matched / max(1, tokens.total() + base.total()), 2
        )
        result[str(path)] = info
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.files), indent=2, ensure_ascii=False))

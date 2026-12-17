"""Offline comparison of Word document bodies only. No input is used by the converter."""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree as ET


def _read(path):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    names = {qn("w:t"), qn("m:t")}
    raw = "".join(n.text or "" for n in root.iter() if n.tag in names)
    # Keep the historical character-4 metric separate. It discards case,
    # signs, script forms and punctuation, which are significant in formulae.
    strict = "".join(unicodedata.normalize("NFC", raw).split())
    text = unicodedata.normalize("NFKC", raw)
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
    return counts, Counter(text[i : i + 4] for i in range(len(text) - 3)), strict


def stats(path):
    return _read(path)[:2]


def sensitive_ngrams(text):
    n = min(4, len(text))
    return (
        Counter(text[i : i + n] for i in range(len(text) - n + 1))
        if text
        else Counter()
    )


def compare(ref, paths):
    counts, base, source = _read(ref)
    reference = sensitive_ngrams(source)
    result = {"reference": counts}
    for path in paths:
        info, tokens, current = _read(path)
        sensitive = sensitive_ngrams(current)
        info["symbol_sensitive_f1"] = round(
            200
            * (reference & sensitive).total()
            / max(1, reference.total() + sensitive.total()),
            2,
        )
        info["same_character_order"] = current == source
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

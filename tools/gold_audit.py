"""Offline comparison of two DOCX bodies, without loading the converter.

Only the main story in XML order is compared. Paragraphs, nested tables and
editable math contribute text, pictures and text boxes contribute counts.
Section limits refer to Word sections, which need not match rendered pages.
No text fragments, document names or paths are emitted in the report.
"""

import argparse
import hashlib
import json
import re
import unicodedata as ud
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree as ET

_STRICT = {
    "http://purl.oclc.org/ooxml/wordprocessingml/main": "w",
    "http://purl.oclc.org/ooxml/officeDocument/math": "m",
    "http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing": "wp",
}
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_COUNTS = {
    qn(tag): name
    for tag, name in {
        "w:p": "paragraphs",
        "w:tbl": "tables",
        "w:tc": "xml_cells",
        "w:drawing": "drawings",
        "wp:inline": "inline_drawings",
        "wp:anchor": "anchored_drawings",
        "w:pict": "vml_pictures",
        "w:txbxContent": "textboxes",
        "m:oMath": "math",
        "m:f": "fractions",
        "m:rad": "radicals",
        "m:sSub": "subscripts",
        "m:sSup": "superscripts",
        "m:sSubSup": "paired_scripts",
    }.items()
}
_TEXT = {qn("w:t"), qn("m:t")}
_BOUNDARIES = {
    qn(name)
    for name in (
        "w:p",
        "w:tab",
        "w:br",
        "w:cr",
        "m:num",
        "m:den",
        "m:sub",
        "m:sup",
        "m:oMath",
    )
}
_SKIP = {qn("w:del"), qn("w:moveFrom"), qn("w:txbxContent")}
_PUNCT = str.maketrans({"。": ".", "“": '"', "”": '"', "‘": "'", "’": "'"})


def _fold(text):
    # Avoid global NFKC, which conflates superscripts, circled digits and
    # regular digits. Keep signs, case and operators in the comparison.
    return "".join(
        ud.normalize("NFKC", c)
        if ud.decomposition(c).startswith(("<wide>", "<narrow>"))
        else c
        for c in text
    ).translate(_PUNCT)


def _body(path):
    with ZipFile(path) as z:
        parser = ET.XMLParser(resolve_entities=False, no_network=True)
        root = ET.fromstring(z.read("word/document.xml"), parser)
    for node in root.iter():
        if isinstance(node.tag, str):
            tag = ET.QName(node)
            if tag.namespace in _STRICT:
                node.tag = qn(_STRICT[tag.namespace] + ":" + tag.localname)
                for key in list(node.attrib):
                    name = ET.QName(key)
                    if name.namespace in _STRICT:
                        node.set(
                            qn(_STRICT[name.namespace] + ":" + name.localname),
                            node.attrib.pop(key),
                        )
    body = root.find(qn("w:body"))
    if body is None:
        raise ValueError("No Word main document body")
    return body


def _walk(node, counts, pieces):
    tag = node.tag
    if tag == _MC + "AlternateContent":
        # Modern and legacy representations of a single drawing may coexist.
        choices = node.findall(_MC + "Choice") or node.findall(_MC + "Fallback")
        if choices:
            _walk(choices[0], counts, pieces)
        return
    if tag == qn("w:r"):
        hidden = node.find(qn("w:rPr") + "/" + qn("w:vanish"))
        if hidden is not None and hidden.get(qn("w:val")) not in {"0", "false", "off"}:
            return
    if tag in _COUNTS:
        counts[_COUNTS[tag]] += 1
    if tag in _SKIP:
        return
    if tag in _TEXT:
        pieces.append(node.text or "")
        return
    if tag in _BOUNDARIES:
        pieces.append(" ")
    for child in node:
        _walk(child, counts, pieces)
    if tag in _BOUNDARIES:
        pieces.append(" ")


def _read(path, limit):
    body = _body(path)
    # A paragraph's section properties close the section AFTER its text.
    # The body-level sectPr describes the final section.
    sections = [[]]
    for child in body:
        sections[-1].append(child)
        if (
            child.tag == qn("w:p")
            and child.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None
        ):
            sections.append([])
    if limit is not None and not 1 <= limit <= len(sections):
        raise ValueError(f"Section limit must be in 1..{len(sections)}")
    counts = Counter(dict.fromkeys(_COUNTS.values(), 0))
    rows = []
    chunks = []
    for section in sections[:limit]:
        local, pieces = Counter(), []
        for child in section:
            _walk(child, local, pieces)
        text = ud.normalize("NFC", "".join(pieces))
        rows.append(dict(chars=len("".join(text.split())), **local))
        counts.update(local)
        chunks.append(text)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    info = dict(
        sha256=sha, total_sections=len(sections), compared_sections=rows, **counts
    )
    return info, " ".join(chunks)


def lcs_length(a, b):
    """Exact, bit-parallel longest common subsequence over arbitrary tokens.

    Each set bit marks a column at which the current prefix LCS increases.
    Repeated characters must match distinct occurrences in their original order.
    """
    if a == b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a
    masks = {}
    for i, token in enumerate(a):
        masks[token] = masks.get(token, 0) | (1 << i)
    state = 0
    for token in b:
        candidates = masks.get(token, 0) | state
        state = candidates & ~(candidates - ((state << 1) | 1))
    return state.bit_count()


def _score(a, b):
    matched = lcs_length(a, b)
    return {
        "reference": len(a),
        "candidate": len(b),
        "matched_in_order": matched,
        "unmatched_reference": len(a) - matched,
        "unmatched_candidate": len(b) - matched,
        "recall": matched / len(a) if a else None,
        "precision": matched / len(b) if b else None,
    }


def _streams(raw):
    folded = _fold(raw)
    yield "strict", "".join(raw.split())
    yield "normalized", "".join(folded.split())
    yield (
        "han",
        "".join(
            c
            for c in folded
            if ud.name(c, "").startswith(
                ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
            )
        ),
    )
    yield "decimal_digits", "".join(c for c in folded if c.isdecimal())
    # Preserve digit runs across style changes. Do not join two values on
    # opposite sides of a tab, cell boundary, exponent or fraction bar.
    yield "digit_runs", re.findall(r"\d+", folded)


def audit(reference, candidate, *, reference_sections=None, candidate_sections=None):
    ref, text = _read(Path(reference), reference_sections)
    cur, actual = _read(Path(candidate), candidate_sections)
    streams = dict(_streams(actual))
    return {
        "reference": ref,
        "candidate": cur,
        "ordered": {
            name: _score(tokens, streams[name]) for name, tokens in _streams(text)
        },
        "scope": [
            "Body XML order only, including table and math text. Excludes headers, footers, deleted content, directly hidden runs, text boxes and graphics text.",
            "Strict uses NFC without whitespace. Normalized additionally folds width variants, curly quotes and the ideographic full stop.",
            "Han ideographs, decimal digits and uninterrupted digit runs are separate projections. No association with a particular field is implied.",
            "Recall and precision are exact LCS length divided by reference and candidate length respectively. Empty denominators yield null.",
            "Sections need not be pages. Tables include layout tables. Object counts do not measure rendering or math correctness.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--reference-sections", type=int, help="Use only the first N reference sections"
    )
    parser.add_argument(
        "--candidate-sections", type=int, help="Use only the first N candidate sections"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() in {
        args.reference.resolve(),
        args.candidate.resolve(),
    }:
        parser.error("Output would replace an input DOCX")
    report = audit(
        args.reference,
        args.candidate,
        reference_sections=args.reference_sections,
        candidate_sections=args.candidate_sections,
    )
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result + "\n", encoding="utf8")
    else:
        print(result)


if __name__ == "__main__":
    main()

"""Local ONNX probes on synthetic cells and symbols. No layout detection claims."""

import argparse
import json
import string
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

from flowdoc.cell_model import crop_ink
from flowdoc.cell_values import value_checks
from flowdoc.inference import Specialists
from flowdoc.inline_tokens import recover_inline_tokens
from flowdoc.parse import LocalOCR
from flowdoc.unirec import UniRec

CASES = (
    ("T", "4", "2", True),
    ("A", "7", "6", True),
    ("3’4", "5.1", "4.0", True),
    ("3’4", "3'4", "1.5", False),
    ("Z", "Z", "8", False),
    ("g", "g", "4", False),
)
FONTS = ("cour", "times-roman", "helv")
SIZES = (7, 10, 15, 22)


def trial(page, models, ocr, size, font, old, visible, peer):
    topo = []
    buckets = []
    x = 100
    for i in range(3):
        y = 120 + (i - 1) * 2.25 * size
        printed = visible if i == 1 else peer
        page.insert_text((x, y), printed, fontsize=size, fontname=font)
        width = fitz.get_text_length(printed, fontname=font, fontsize=size)
        item = {
            "text": old if i == 1 else peer,
            "id": str(i),
            "box": [
                x - 0.14 * size,
                y - 0.94 * size,
                x + width + 0.14 * size,
                y + 0.14 * size,
            ],
            "source": "ocr",
            "confidence": 0.42 if i == 1 else 0.999,
        }
        rect = [x - size, y - 1.5 * size, x + 4 * size, y + 0.75 * size]
        topo.append((i, 0, i + 1, 1))
        buckets.append((rect, [item]))
    issues = []
    changes = value_checks(
        page, models, ocr, topo, buckets, issues, crop_ink=crop_ink, enabled=True
    )
    proposal = (changes.get(1) or {}).get("text")
    return proposal, issues[0]["reason"] if issues else "unmodified"


def cells():
    models = Specialists()
    ocr = LocalOCR()
    controls = [(c, c, "4", False) for c in string.ascii_letters if c not in ("g", "Z")]
    report = {
        "scope": "Local recognition only. Synthetic input spans and reliable adjacent fields. No whole-page OCR or grid detection. A true apostrophe may be curved in the OCR input.",
        "fonts": FONTS,
        "sizes_pt": SIZES,
        "low_confidence": 0.42,
        "models": ["RapidOCR recognition only", "PP-OCRv6 rec"],
        "network": "socket.connect blocked",
        "groups": {},
    }
    with (
        fitz.open() as pdf,
        patch("socket.socket.connect", side_effect=AssertionError("network")),
    ):
        for group, cases in (("base", CASES), ("extra_letters", controls)):
            count = Counter()
            reasons = Counter()
            failures = []
            for size in SIZES:
                for font in FONTS:
                    for old, visible, peer, edit in cases:
                        proposal, reason = trial(
                            pdf.new_page(), models, ocr, size, font, old, visible, peer
                        )
                        count["positive" if edit else "negative"] += 1
                        reasons[reason] += 1
                        if edit and proposal == visible:
                            count["correct_edit"] += 1
                        elif not edit and proposal is None:
                            count["protected"] += 1
                        else:
                            count["false_edit" if proposal is not None else "miss"] += 1
                            failures.append(
                                {
                                    "size": size,
                                    "font": font,
                                    "old": old,
                                    "visible": visible,
                                    "proposal": proposal,
                                }
                            )
            report["groups"][group] = {
                "counts": {
                    k: count[k]
                    for k in (
                        "positive",
                        "negative",
                        "correct_edit",
                        "protected",
                        "false_edit",
                        "miss",
                    )
                },
                "reasons": dict(reasons),
                "failures": failures,
            }
            print(group, count)
    report["rec6_calls"] = models.calls.get("rec6/inference.onnx", 0)
    return report


def symbols():
    models, uni = Specialists(), UniRec()
    samples = []
    with patch("socket.socket.connect", side_effect=AssertionError("offline")):
        for font, pt, token, kind in product(
            ("helv", "cour", "tiro"),
            (10, 22),
            ("Q3", "T4", "N7"),
            ("sub", "sup", "normal"),
        ):
            with fitz.open() as d:
                pg = d.new_page(width=250, height=180)
                x = 60
                y = 75
                first = fitz.get_text_length(token[0], fontname=font, fontsize=pt)
                pg.insert_text((x, y), token[0], fontname=font, fontsize=pt)
                dy = {"sub": 0.18, "sup": -0.38, "normal": 0}[kind] * pt
                small = pt * (1 if kind == "normal" else 0.62)
                pg.insert_text(
                    (x + first, y + dy), token[1], fontname=font, fontsize=small
                )
                end = (
                    x
                    + first
                    + fitz.get_text_length(token[1], fontname=font, fontsize=small)
                )
                box = [x - 0.07 * pt, y - 0.92 * pt, end + 0.07 * pt, y + 0.27 * pt]
                pix = pg.get_pixmap(matrix=fitz.Matrix(3, 3))
                scan = d.new_page(width=250, height=180)
                scan.insert_image(scan.rect, pixmap=pix)
                item = {
                    "text": token,
                    "id": "n",
                    "source": "ocr",
                    "box": box,
                    "size": pt,
                    "confidence": 0.95,
                }
                prop = {"type": "inline_formula", "box": box, "score": 0.96}
                report = recover_inline_tokens(scan, [prop], [item], models, [], uni)
                read = item.get("inline_tokens", [{}])[0].get("expr")
                expected = {
                    "sub": token[0] + "_{" + token[1] + "}",
                    "sup": token[0] + "^{" + token[1] + "}",
                    "normal": None,
                }[kind]
                samples.append(
                    {
                        "kind": kind,
                        "font": font,
                        "pt": pt,
                        "text": token,
                        "correct": expected == read,
                        "candidate": read,
                        "refused": report["rejected"],
                    }
                )
    print(Counter((t["kind"], t["correct"]) for t in samples), models.calls, uni.calls)
    return {
        "cases": samples,
        "scope": "Synthetic source lines and proposals; real rasterized local inference. No end-to-end claims.",
        "calls": models.calls,
        "unirec": uni.calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, probe in (("cell_stress", cells), ("symbol_stress", symbols)):
        target = args.folder / (name + ".json")
        target.write_text(
            json.dumps(probe(), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()

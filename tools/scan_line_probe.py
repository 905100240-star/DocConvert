"""Local PP-OCRv6 controlled dropout check, independent of conversion inputs.

The three OCR regions are detected in an image-only PDF. The two neighbours
and paragraph proposal are supplied deliberately to isolate line recovery.
All strings below are generated fixtures, never used by the application.
"""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import patch

import pymupdf as fitz
from flowdoc.detector6 import detect, supplement
from flowdoc.inference import Specialists
from flowdoc.parse import overlap


def probe(models, page, spans, layout, regions, sample):
    result = {}
    for tag in ["v10", "v101"]:
        working = deepcopy(spans)
        with patch("flowdoc.scan_rescue.bridge") if tag == "v10" else nullcontext():
            supplement(page, working, layout, models, [], regions)
        extra = [
            s for s in working[len(spans) :] if overlap(s["box"], sample["box"]) > 0.6
        ]
        if not extra:
            outcome = "abstain"
        elif len(extra) == 1 and extra[0]["text"].strip() == sample["text"].strip():
            outcome = "exact"
        elif len(extra) == 1 and "".join(extra[0]["text"].split()) == "".join(
            sample["text"].split()
        ):
            outcome = "spacing"
        else:
            outcome = "different"
        result[tag] = outcome
    return result


def synthetic():
    models = Specialists()
    trials = []
    examples = [
        "Detailed records remain available",
        "Early morning sunshine",
        "Check your reading position",
        "The library closes after lunch",
        "Different views of the valley",
        "Local archives preserve evidence",
        "Please review the final document",
        "Data quality remains important",
        "Costs were 1200 last year",
        "Examples include x+y and z",
    ]
    for i, text in enumerate(examples):
        for factor in [0.5, 1, 2]:
            dx = [24, 50, 77][i % 3]
            top = [46, 70, 90][i % 3]
            lines = [
                "A longer paragraph appears before this line",
                text,
                "Another paragraph follows in the same area",
            ]
            with fitz.open() as orig, fitz.open() as doc:
                p = orig.new_page(width=400, height=210)
                for j, line in enumerate(lines):
                    p.insert_text(
                        (dx, top + j * 24),
                        line,
                        fontname="helv" if i % 2 else "tiro",
                        fontsize=13,
                    )
                q = doc.new_page(width=400 * factor, height=210 * factor)
                q.insert_image(
                    q.rect,
                    stream=p.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False).tobytes(
                        "png"
                    ),
                )
                regions = detect(q, models)
                entry = dict(
                    index=i,
                    scale=factor,
                    regions=len(regions),
                    class_name="plain" if i < 8 else "numeric_or_math",
                )
                if len(regions) != 3:
                    trials.append(dict(entry, v10="skipped", v101="skipped"))
                    continue
                spans = [
                    dict(
                        id=str(k),
                        text=lines[k],
                        box=list(regions[k]),
                        source="ocr",
                        confidence=0.99,
                    )
                    for k in (0, 2)
                ]
                layout = [
                    dict(
                        type="text",
                        score=0.99,
                        box=list(regions[0] | regions[1] | regions[2]),
                    )
                ]
                result = probe(
                    models,
                    q,
                    spans,
                    layout,
                    regions,
                    dict(box=list(regions[1]), text=text),
                )
                trials.append(dict(entry, **result))

    return trials


if __name__ == "__main__":
    records = synthetic()
    for tag in ["v10", "v101"]:
        print(tag, Counter((v["class_name"], v[tag]) for v in records))

"""Compare paired scan anchors across two local renderings of identical source pages."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import pymupdf as fitz

from flowdoc.placement import anchors, image_offsets, leaves, norm


def measure(ir, before, after):
    pairs = {"text": [], "images": []}
    with fitz.open(before) as old, fitz.open(after) as new:
        if not len(old) == len(new) == len(ir["pages"]):
            raise ValueError("Page counts must match before comparing positions")
        for pg, a, b in zip(ir["pages"], old, new):
            if not pg.get("scan"):
                continue
            if any(
                abs(p.rect.width - pg["width"]) > 1
                or abs(p.rect.height - pg["height"]) > 1
                for p in (a, b)
            ):
                raise ValueError("Rendered page size does not match source")
            ids = {
                sid
                for band in pg["sections"]
                for c in band["columns"]
                for block in c["blocks"]
                for v in leaves(block)
                if v["kind"] == "p"
                for sid in v["ids"]
            }
            # The rendered prefix must be unique on both pages. Exclude
            # repeated source fragments too, even if only one copy survived.
            spans = [s for s in pg["source"] if s["id"] in ids]
            eligible = set()
            lines = [norm(s["text"]) for s in spans]
            for s, line in zip(spans, lines):
                if line and sum(line in v for v in lines) == 1:
                    eligible.add(s["id"])
            for key, match in (("text", anchors), ("images", image_offsets)):
                left, right = match(pg, a), match(pg, b)
                common = left.keys() & right.keys()
                if key == "text":
                    common &= eligible
                pairs[key].extend((left[i], right[i]) for i in sorted(common))
    return pairs


def summarize(items):
    result = {}
    for key, pairs in items.items():
        data = result[key] = {"count": len(pairs)}
        if not pairs:
            continue
        for j, version in enumerate(("v4", "v5")):
            values = data[version] = {}
            for m, axis in enumerate("xy"):
                errors = sorted(abs(v[j][m]) for v in pairs)
                values["mean_abs_" + axis + "_pt"] = round(mean(errors), 2)
                values["p90_abs_" + axis + "_pt"] = round(
                    errors[math.ceil(0.9 * len(errors)) - 1], 2
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ir", "before_pdf", "after_pdf"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = json.loads(args.ir.read_text(encoding="utf8"))
    print(
        json.dumps(summarize(measure(data, args.before_pdf, args.after_pdf)), indent=2)
    )

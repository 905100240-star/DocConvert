"""Measure scan structure after rendering. No reference text is required.

Run with python -m tools.scan_structure_audit RENDERS [--baseline DIR ...].
Every render needs a matching automatic JSON and DOCX. Baseline directories
only supply earlier automatic JSON. No document text goes into the report.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pymupdf as fitz

from flowdoc.quality import inspect_docx, page_blocks


def read(path):
    return json.loads(path.read_text("utf8"))


def evidence(ir):
    return Counter(
        (page["number"], item["id"], item["text"])
        for page in ir["pages"]
        for s in page["source"]
        for item in (s["initial"] if s.get("method") == "stacked_math" else [s])
    )


def grids(ir):
    return [
        dict(
            page=p["number"],
            columns=len(t["widths"]),
            rows=len(t["heights"]),
            cells=len(t["cells"]),
            row_cells=[
                sum(c["r"] == i for c in t["cells"]) for i in range(len(t["heights"]))
            ],
            editable_lines=sum(len(c.get("scan_lines", [])) for c in t["cells"]),
        )
        for p in ir["pages"]
        for t in page_blocks(p)
        if t["kind"] == "table"
    ]


def anchors(ir, rendered):
    """Match stamp boxes one-to-one on the same sheet, including all four edges."""
    distances = []
    with fitz.open(rendered) as doc:
        if len(doc) != len(ir["pages"]):
            raise ValueError(f"Page count changed in {rendered}")
        for page, source in zip(doc, ir["pages"]):
            boxes = [i["bbox"] for i in page.get_image_info()]
            for layer in source.get("scan_layers", []):

                def distance(box):
                    return max(abs(u - v) for u, v in zip(box, layer["box"]))

                if not boxes:
                    raise ValueError(f"Missing layer on page {source['number']}")
                box = min(boxes, key=distance)
                distances.append(round(distance(box), 3))
                boxes.remove(box)
    return distances


def audit(folder, baselines):
    earlier = {}
    for directory in baselines:
        for path in sorted(directory.glob("*.json")):
            old = read(path)
            if (
                isinstance(old, dict)
                and old.get("pages")
                and old.get("sha256")
                and not old.get("review")
            ):
                earlier.setdefault(old["sha256"], old)
    results = {}
    for path in sorted(folder.glob("*.json")):
        ir = read(path)
        if ir.get("review") or ir["sha256"] in results:
            raise ValueError(f"Duplicate or manually reviewed input in {path}")
        q = inspect_docx(path.with_suffix(".docx"), ir)
        row = dict(
            file=path.stem,
            pages=len(ir["pages"]),
            tables=grids(ir),
            layers=anchors(ir, path.with_suffix(".pdf")),
            math=q["math"],
            readback=q["ir_readback"],
            review_pages=q["coverage_review"],
            stacked=sum(
                s.get("method") == "stacked_math"
                for p in ir["pages"]
                for s in p["source"]
            ),
        )
        old = earlier.get(ir["sha256"])
        if old:
            before, after = evidence(old), evidence(ir)
            row.update(
                previous_tables=grids(old),
                previous_math=old["quality"]["math"],
                previous_spans=before.total(),
                unmatched_previous=(before - after).total(),
                unmatched_current=(after - before).total(),
            )
        results[ir["sha256"]] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    parser.add_argument("--baseline", nargs="+", type=Path, default=[])
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    result = json.dumps(
        audit(opts.renders, opts.baseline), ensure_ascii=False, indent=2
    )
    if opts.out:
        opts.out.write_text(result, encoding="utf8")
    else:
        print(result)

"""Offline paired audit of two sets of DOCX, automatic IR and Word-rendered PDF.

No reference answers or sample identifiers. Each directory must contain
matching triplets, one conversion per input digest. Counts compare against
OCR coordinates, not against independently transcribed ground truth.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf as fitz

from flowdoc.placement import anchors, image_offsets
from flowdoc.quality import inspect_docx, ordered_body
from flowdoc.scan_width import widths


def manifest(root):
    result = {}
    for ir_path in sorted(root.glob("*.json")):
        ir = json.loads(ir_path.read_text("utf8"))
        key = ir["sha256"]
        if key in result or ir.get("review"):
            raise ValueError(f"Duplicate or manually reviewed input: {ir_path}")
        doc = ir_path.with_suffix(".docx")
        rendered = ir_path.with_suffix(".pdf")
        if not doc.is_file() or not rendered.is_file():
            raise FileNotFoundError(f"Missing DOCX or render for {ir_path}")
        result[key] = (ir_path, ir, inspect_docx(doc, ir))
    if not result:
        raise ValueError(f"No inputs in {root}")
    return result


def summary(values):
    if not values:
        return {"count": 0}
    data = np.abs(np.asarray(values, dtype=float))
    return dict(
        count=len(data),
        mean=np.mean(data, 0).round(3).tolist(),
        p90=np.percentile(data, 90, 0).round(3).tolist(),
        worst=data.max(0).round(3).tolist(),
    )


def positioned(ir, render):
    hits = {}
    images = {}
    for i, (pg, page) in enumerate(zip(ir["pages"], render)):
        if not pg.get("scan") or pg.get("isolated_graphics"):
            continue
        sources = {s["id"]: s for s in pg["source"]}
        for sid, xy in anchors(pg, page).items():
            s = sources[sid]
            hits[i, sid, s["text"], tuple(s["box"])] = xy
        for r, xy in image_offsets(pg, page).items():
            images[i, r] = xy
    ends = {}
    for (i, _, _), (b, err, *_) in widths(ir, render).items():
        ends[i, b["ids"][0], b["runs"][0]["text"], tuple(b["box"])] = (err,)
    return {"line_start_xy": hits, "figure_xy": images, "right_edge": ends}


def compare(folder_a, folder_b):
    a, b = map(manifest, [folder_a, folder_b])
    if a.keys() != b.keys():
        raise ValueError("Mismatched PDF sources")
    rows = []
    data = {name: [] for name in ("line_start_xy", "figure_xy", "right_edge")}
    lost = Counter()
    gained = Counter()
    for sha in sorted(a):
        pairs = (a[sha], b[sha])
        n = len(pairs[0][1]["pages"])
        if n != len(pairs[1][1]["pages"]):
            raise ValueError("IR page counts differ")
        before, after = ["".join(ordered_body(ir)) for _, ir, _ in pairs]
        row = dict(
            input=sha,
            name=pairs[0][0].stem,
            expected=n,
            same_body_characters=before == after,
            readback=[q["ordered_body"] for _, _, q in pairs],
            tables=[q["validated_tables"] for _, _, q in pairs],
            math=[q["math"] for _, _, q in pairs],
            source_review=[q["coverage_review"] for _, _, q in pairs],
        )
        locations = []
        counts = []
        for path, ir, _ in pairs:
            with fitz.open(path.with_suffix(".pdf")) as rd:
                counts.append(len(rd))
                if len(rd) == n:
                    locations.append(positioned(ir, rd))
        row["rendered"] = counts
        if len(locations) == 2:
            for name in data:
                x, y = [loc[name] for loc in locations]
                samples = [(*x[k], *y[k]) for k in sorted(x.keys() & y.keys())]
                data[name].extend(samples)
                lost[name] += len(x.keys() - y.keys())
                gained[name] += len(y.keys() - x.keys())
                row[name] = dict(
                    summary(samples),
                    lost=len(x.keys() - y.keys()),
                    gained=len(y.keys() - x.keys()),
                )
        rows.append(row)
    return dict(
        documents=len(rows),
        expected_pages=sum(r["expected"] for r in rows),
        rendered_match=[
            sum(r["rendered"][i] == r["expected"] for r in rows) for i in range(2)
        ],
        same_body_characters=sum(r["same_body_characters"] for r in rows),
        order="absolute pt, [old x, old y, new x, new y] or [old right, new right]",
        metrics={
            k: dict(summary(v), lost=lost[k], gained=gained[k]) for k, v in data.items()
        },
        results=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    payload = compare(args.old, args.new)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k != "results"}, ensure_ascii=False
        )
    )

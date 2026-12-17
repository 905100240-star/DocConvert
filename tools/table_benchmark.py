"""Rasterize one page, convert the scan alone, then check data by original cell position.

This test is for native ruled tables with plain text. It does not score equations.
"""

import argparse
import json
import tempfile
import unicodedata
from pathlib import Path

import docx
import pymupdf as fitz

from flowdoc.__main__ import convert


def plain(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def compare_cells(tables, result):
    found = docx.Document(result).tables
    counts = []
    for i, expected in enumerate(tables):
        grid = found[i] if i < len(found) else None
        data = (
            {
                (a, b): plain(c.text)
                for a, r in enumerate(grid.rows)
                for b, c in enumerate(r.cells)
            }
            if grid is not None
            else {}
        )
        keys = {
            (a, b): plain(v)
            for a, r in enumerate(expected)
            for b, v in enumerate(r)
            if v and plain(v)
        }
        counts.append(
            dict(
                expected_shape=[len(expected), len(expected[0])],
                actual_shape=[len(grid.rows), len(grid.columns)]
                if grid is not None
                else None,
                matches=sum(data.get(k) == v for k, v in keys.items()),
                nonempty=len(keys),
            )
        )
    return counts


def benchmark(source, number, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with fitz.open(source) as src, tempfile.TemporaryDirectory() as tmp:
        page = src[number - 1]
        expected = [t.extract() for t in page.find_tables().tables]
        scan = Path(tmp) / "scan.pdf"
        with fitz.open() as pdf:
            p = pdf.new_page(width=page.rect.width, height=page.rect.height)
            p.insert_image(p.rect, pixmap=page.get_pixmap(dpi=200))
            pdf.save(scan)
        report = dict(page=number, dpi=200)
        for specialist, name in ((False, "baseline"), (True, "specialists")):
            output = folder / f"{name}.docx"
            ir = convert(
                scan, output, cache=Path(tmp) / "cache", specialists=specialist
            )
            assert ir["pages"][0]["scan"] and not ir["review"]
            report[name] = dict(
                calls=ir["specialist_calls"], tables=compare_cells(expected, output)
            )
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("page", type=int)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    result = benchmark(args.source, args.page, args.folder)
    data = json.dumps(result, ensure_ascii=False, indent=2)
    (args.folder / "metrics.json").write_text(data, encoding="utf8")
    print(data)

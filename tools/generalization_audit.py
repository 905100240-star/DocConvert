"""Compare paired automatic runs offline. Never import this module in the converter.

Each manifest entry binds a distinct source and a page interval to an input SHA.
The report contains counts and hashes, not source text or paths. Equality between
versions measures stability only. It cannot detect a mistake shared by both.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def structure(e):
    if e.tag in (M + "t", W + "t"):
        return (e.tag, e.text)
    return (
        e.tag,
        e.get(M + "val"),
        tuple(structure(child) for child in e if child.tag.startswith(M)),
    )


def inspect(base, item):
    prefix = base / item["key"]
    ir = read(prefix.with_suffix(".json"))
    run = read(prefix.with_suffix(".run"))
    if (
        run["returncode"]
        or ir["sha256"] != item["sha256_input"]
        or ir["review"] is not None
    ):
        raise ValueError(f"Unpaired, reviewed or failed conversion {prefix}")
    if len(ir["pages"]) != item["last"] - item["first"] + 1:
        raise ValueError(f"Page count mismatch in {prefix}")
    with ZipFile(prefix.with_suffix(".docx")) as doc:
        body = doc.read("word/document.xml")
        parts = [body] + [
            doc.read(f)
            for f in sorted(doc.namelist())
            if re.fullmatch(r"word/(header|footer)\d+\.xml", f)
        ]
        media = sorted(
            hashlib.sha256(doc.read(f)).hexdigest()
            for f in doc.namelist()
            if f.startswith("word/media/")
        )
    roots = [ET.fromstring(data) for data in parts]

    def nodes(tag):
        return [node for root in roots for node in root.iter(tag)]

    txt = "".join(
        n.text or ""
        for root in roots
        for n in root.iter()
        if n.tag in (W + "t", M + "t")
    )
    formulas = [structure(n) for n in nodes(M + "oMath")]
    grids = [
        [
            (n.tag, n.get(W + "val"), n.get(W + "w"))
            for n in t.iter()
            if n.tag
            in (W + "gridCol", W + "tr", W + "tc", W + "gridSpan", W + "vMerge")
        ]
        for t in nodes(W + "tbl")
    ]
    cols = [[len(s["columns"]) for s in p["sections"]] for p in ir["pages"]]
    stats = dict(
        pages=len(ir["pages"]),
        scans=sum(bool(p["scan"]) for p in ir["pages"]),
        chars=len(txt),
        tables=len(grids),
        formulas=len(formulas),
        drawings=len(nodes(W + "drawing")),
        paragraphs=len(nodes(W + "p")),
        textboxes=len(nodes(W + "txbxContent")),
        unirec=ir["specialist_calls"].get("unirec/unirec_encoder.onnx", 0),
        vl=ir["paddle_vl"]["calls"],
        vl_accepted=ir["paddle_vl"]["accepted"],
        vl_failed=int(ir["paddle_vl"]["failed"]),
        readback_ok=int(ir["quality"].get("ir_readback") == "ok"),
    )
    return stats, dict(
        text=txt, math=formulas, tables=grids, columns=cols, media=media, xml=parts
    )


def compare(directory, a="v8", b="v81"):
    manifest = read(directory / "manifest.json")
    if not manifest or len({item["sha256_source"] for item in manifest}) != len(
        manifest
    ):
        raise ValueError("Empty manifest or duplicate source")
    totals = {a: Counter(), b: Counter()}
    results = []
    changes = Counter()
    for item in manifest:
        k = item["key"]
        if (
            not re.fullmatch(r"[\w-]+", k)
            or sha(directory / "src" / (k + ".pdf")) != item["sha256_input"]
        ):
            raise ValueError(f"Invalid input {k!r}")
        sa, raw_a = inspect(directory / a, item)
        sb, raw_b = inspect(directory / b, item)
        totals[a].update(sa)
        totals[b].update(sb)
        changed = [key for key in raw_a if raw_a[key] != raw_b[key]]
        changes.update(changed)
        results.append(
            {
                **item,
                a: sa,
                b: sb,
                "changed": changed,
                "missing_chars": sum(
                    (Counter(raw_a["text"]) - Counter(raw_b["text"])).values()
                ),
                "added_chars": sum(
                    (Counter(raw_b["text"]) - Counter(raw_a["text"])).values()
                ),
            }
        )
    return dict(
        documents=len(results),
        manifest_sha256=sha(directory / "manifest.json"),
        totals=totals,
        changed_documents=changes,
        results=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    report = compare(args.directory)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))

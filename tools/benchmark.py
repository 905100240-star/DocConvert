"""Reproduce both variants and separately compare them with local reference DOCX files."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowdoc.__main__ import convert
from tools.compare import compare

CASES = [("exam", "山西卷"), ("paper", "论文"), ("journal", "龙门石窟")]


def single(items, label):
    files = [p for p in items if not p.name.startswith("~$")]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {label}: {files}")
    return files[0]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(base, dest, reuse, fit):
    report = {}
    for key, name in CASES:
        folder = base / (name + "-流式回写")
        pdf = single(folder.glob("*.pdf"), "source PDF")
        entry = {"sha256": sha(pdf)}
        variants = []
        for mode in ("automatic", "docx"):
            out = dest / mode / (key + ".docx")
            if not reuse:
                profile = (
                    ROOT / "profiles" / (key + ".json") if mode == "docx" else None
                )
                ir = convert(pdf, out, profile=profile, fit=fit)
                entry[mode] = {
                    "quality": ir["quality"],
                    "issues": Counter(o["code"] for o in ir["issues"]),
                    "renders": ir.get("renders", []),
                }
            variants.append(out)
        # Reference files enter only after both conversions have finished.
        ref = single(folder.glob("*流式*.docx"), "primary reference")
        entry["reference"] = ref.name
        alt = base / "wps" / pdf.name
        if (
            alt.is_file()
            and sha(alt) == entry["sha256"]
            and alt.with_suffix(".docx").is_file()
        ):
            variants.append(alt.with_suffix(".docx"))
        metrics = compare(ref, variants)
        entry["body"] = {"reference": metrics["reference"]}
        for label, item in zip(("automatic", "reviewed", "wps"), variants):
            entry["body"][label] = metrics[str(item)]
        report[key] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base", type=Path, help="Local directory with the three reference folders"
    )
    parser.add_argument("--dest", type=Path, default=ROOT / "output" / "regression")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Read existing automatic/ and docx/ files without writing DOCX",
    )
    parser.add_argument("--skip-fit", action="store_true")
    args = parser.parse_args()
    results = evaluate(args.base, args.dest, args.reuse, not args.skip_fit)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

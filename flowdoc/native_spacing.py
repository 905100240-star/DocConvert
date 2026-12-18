"""Check a paragraph-wide tracking change against actual native line breaks."""

import unicodedata
from statistics import median

import pymupdf as fitz

from .dual_axis import safe_axes
from .parse import row_groups
from .placement import norm


def _glyphs(page):
    chars = []
    positions = []
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            if line.get("wmode") or line["dir"][0] < 0.99:
                continue
            start = True
            for span in line["spans"]:
                for item in span["chars"]:
                    for c in norm(item["c"]):
                        chars.append(c)
                        positions.append((item["bbox"], start))
                        start = False
    return "".join(chars), positions


def _measure(ir, rendered):
    coords = {}
    aligned = set()
    proposals = {}
    if len(rendered) != len(ir["pages"]):
        return coords, aligned, proposals
    for i, pg in enumerate(ir["pages"]):
        if not pg.get("native_flow"):
            continue
        text, boxes = _glyphs(rendered[i])
        src = {s["id"]: s for s in pg["source"]}
        col = pg["sections"][0]["columns"][0]
        for j, b in enumerate(col["blocks"]):
            lines = row_groups([src[sid] for sid in b["ids"]])
            raw = "".join(s["text"] for row in lines for s in row)
            key = norm(raw)
            # Normalizing a complete paragraph can compose glyphs across
            # source runs. Do not use per-run offsets in that case.
            if (
                not key
                or text.count(key) != 1
                or "".join(norm(s["text"]) for row in lines for s in row) != key
            ):
                continue
            index = text.index(key)
            steps = []
            misses = 0
            for k, row in enumerate(lines):
                value = "".join(norm(s["text"]) for s in row)
                if not value:
                    continue
                end = index + len(value)
                (x, y, _, v), start = boxes[index]
                a, t, _, d = row[0]["box"]
                tag = (i, j, k)
                coords[tag] = (x - a, (y + v - t - d) / 2)
                if start:
                    aligned.add(tag)
                elif k:
                    misses += 1
                if k + 1 < len(lines) and end < len(boxes):
                    width = col["width"] - (0 if k else b.get("indent", 0))
                    advances = [r[2] - r[0] for r, _ in boxes[index:end]]
                    # Aim halfway between the last fitting glyph and overflow
                    # of the first continuation glyph. Use one step per paragraph.
                    nxt = boxes[end][0]
                    steps.append(
                        (width - sum(advances) - (nxt[2] - nxt[0]) / 2) / len(advances)
                    )
                index = end
            if (
                not misses
                or not steps
                or b.get("role") != "body"
                or b.get("source_rules")
                or b.get("tracking")
                or b.get("tabs")
                or b.get("align") != "left"
                or b.get("bold")
                or any(
                    c.isspace()
                    or unicodedata.category(c)[0] in {"M", "C"}
                    or unicodedata.bidirectional(c) in {"R", "AL", "AN"}
                    for c in raw
                )
                or len(key) != len(raw)
            ):
                continue
            em = b["size"] * pg["scale"][0]
            step = round(20 * median(steps)) / 20
            if 0 < step <= em / 8 and max(steps) - min(steps) < em / 16:
                proposals[i, j] = (b, step)
    return coords, aligned, proposals


def calibrate_native(pdf, ir, path, selected, best, history, index, office):
    from .quality import compile_doc, inspect_docx, render

    if ir.get("review") or not any(p.get("native_flow") for p in ir["pages"]):
        return selected, best
    if not selected.with_suffix(".pdf").is_file():
        return selected, best
    with fitz.open(selected.with_suffix(".pdf")) as doc:
        old, starts, trial = _measure(ir, doc)
    for attempt in range(3):
        if not trial:
            break
        accepted = False
        try:
            for b, t in trial.values():
                b["tracking"] = t
            target = path.parent / f"native-{attempt}" / path.name
            target.parent.mkdir()
            compile_doc(pdf, ir, target)
            inspect_docx(target, ir)
            result = render(target, index, office)
            with fitz.open(target.with_suffix(".pdf")) as doc:
                new, actual, _ = _measure(ir, doc)
            gained = {k[:2] for k in actual - starts}
            lost = {k[:2] for k in starts - actual}
            keep = gained - lost
            if result["pages"] > best["pages"] and result["spill"]:
                keep = {k for k in trial if k[0] + 1 not in result["spill"]}
            accepted = (
                set(trial) <= keep
                and starts <= actual
                and result["pages"] == best["pages"]
                and result["matched_anchors"] >= best["matched_anchors"]
                and set(result["spill"]) <= set(best["spill"])
                and safe_axes(old, new)
            )
            history.append(
                dict(
                    result,
                    stage="native_spacing",
                    paragraphs=len(trial),
                    recovered=len(actual - starts) if new else None,
                    lost=len(starts - actual) if new else None,
                    accepted=accepted,
                )
            )
            if accepted:
                return target, result
        finally:
            if not accepted:
                for b, t in trial.values():
                    b.pop("tracking", None)
        if set(trial) <= keep:
            break
        trial = {k: v for k, v in trial.items() if k in keep}
    return selected, best

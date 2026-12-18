"""Bounded scan tracking from observed glyph extents in the actual renderer."""

from collections import defaultdict
from statistics import mean
import unicodedata

import pymupdf as fitz

from .dual_axis import observe as landmarks, safe_axes
from .placement import norm


def rendered_spans(page):
    """Index visible text by whole rendered line, retaining its true last edge."""
    lookup = defaultdict(list)
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for line in block.get("lines", ()):
            if line.get("wmode") or line["dir"][0] < 0.99:
                continue
            chars = [c for span in line["spans"] for c in span["chars"] if norm(c["c"])]
            if not chars:
                continue
            text = norm("".join(c["c"] for c in chars))
            lookup[text].append((chars[0]["bbox"][0], chars[-1]["bbox"][2]))
    return lookup


def candidate(b, col, scale):
    if (
        b["kind"] != "p"
        or b.get("lines") != 1
        or b.get("align") != "left"
        or b.get("method")
        or b.get("tabs")
        or b.get("rule")
        or b.get("markup")
        or b.get("role") != "body"
        or len(b.get("ids", ())) != 1
        or len(b.get("runs", ())) != 1
        or b.get("bold")
        or b.get("wrap_at")
    ):
        return
    run = b["runs"][0]
    if any(run.get(k) for k in ("expr", "icon", "pos", "underline", "shade")):
        return
    raw = run["text"].strip()
    # Tracking assumes independently spaced glyphs; reject controls, joined
    # scripts, combining marks, tabs, and normalization with changed length.
    if (
        not raw
        or len(norm(raw)) < 8
        or len(norm(raw)) != len("".join(raw.split()))
        or any(
            unicodedata.category(c)[0] in {"M", "C"}
            or unicodedata.bidirectional(c) in {"R", "AL", "AN"}
            for c in raw
        )
    ):
        return
    x, y, u, v = b["box"]
    em = b["size"] * scale
    if (
        em <= 0
        or u - x < 5 * em
        or not 0.5 * em < v - y < 2 * em
        or x < col["left"] - em / 2
        or u > col["left"] + col["width"] + em / 2
    ):
        return
    return norm(raw), len(raw), em


def widths(ir, rendered):
    result = {}
    if len(rendered) != len(ir["pages"]):
        return result
    for i, (pg, page) in enumerate(zip(ir["pages"], rendered)):
        if not pg.get("aligned") or not pg.get("scan"):
            continue
        lookup = rendered_spans(page)
        sources = {s["id"]: s for s in pg["source"]}
        for j, col in enumerate(pg["sections"][0]["columns"]):
            for k, b in enumerate(col["blocks"]):
                row = candidate(b, col, pg["scale"][0])
                if not row:
                    continue
                text, n, em = row
                src = sources.get(b["ids"][0])
                if (
                    not src
                    or src.get("source") != "ocr"
                    or src.get("vertical")
                    or src.get("confidence", 0) < 0.9
                    or norm(src["text"]) != text
                    or len(lookup[text]) != 1
                ):
                    continue
                l, r = lookup[text][0]
                x, y, u, v = src["box"]
                if abs(l - x) > em / 2 or r <= l:
                    continue
                # Target an ink edge within the usable column. Keep half an em
                # to absorb the variation between ink and character advances.
                end = min(u, col["left"] + col["width"] - em / 2)
                result[i, j, k] = (b, round(r - u, 3), end - r, n, em, r - l)
    return result


def tracking(entry):
    b, err, room, n, em, length = entry
    if "tracking" in b or err >= -em / 2 or room <= em / 2 or -err > length / 3:
        return
    # Expand only. Cap the change per glyph to keep words readable.
    step = round(20 * min(room / n, em / 8)) / 20
    if 0 < step and step * n <= room + em / 4:
        return step


def calibrate_widths(pdf, ir, path, selected, best, history, index, office):
    from .quality import compile_doc, inspect_docx, render

    if (
        not selected.with_suffix(".pdf").is_file()
        or ir.get("review")
        or not any(p.get("aligned") and p.get("scan") for p in ir["pages"])
    ):
        return selected, best
    with fitz.open(selected.with_suffix(".pdf")) as prior:
        first = widths(ir, prior)
        changes = {k: v for k, item in first.items() if (v := tracking(item))}
        if not changes:
            return selected, best
        old, _ = landmarks(ir, prior)
    for step in range(2):
        accepted = False
        try:
            for k, v in changes.items():
                first[k][0]["tracking"] = v
            other = path.parent / f"widths-{step}" / path.name
            other.parent.mkdir()
            compile_doc(pdf, ir, other)
            inspect_docx(other, ir)
            info = render(other, index, office)
            with fitz.open(other.with_suffix(".pdf")) as trial:
                final = widths(ir, trial)
                new, _ = landmarks(ir, trial)
            passed = {
                k: v
                for k, v in changes.items()
                if k in final and abs(final[k][1]) < abs(first[k][1])
            }
            before = round(mean(abs(first[k][1]) for k in changes), 3)
            after = round(mean(abs(final[k][1]) for k in passed), 3) if passed else None
            accepted = (
                info["pages"] == best["pages"]
                and len(passed) == len(changes)
                and info["matched_anchors"] >= best["matched_anchors"]
                and set(info["spill"]) <= set(best["spill"])
                and first.keys() <= final.keys()
                and safe_axes(old, new)
                and after < before
            )
            history.append(
                dict(
                    info,
                    stage="line_width",
                    accepted=accepted,
                    lines=len(changes),
                    verified=len(passed),
                    before_pt=before,
                    after_pt=after,
                )
            )
            if accepted:
                return other, info
        finally:
            if not accepted:
                for k in changes:
                    first[k][0].pop("tracking", None)
        if not passed or len(passed) == len(changes):
            break
        changes = passed
    return selected, best

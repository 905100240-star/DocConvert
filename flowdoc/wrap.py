"""Measure natural paragraph wrapping without inserting hard line breaks."""

from itertools import accumulate

import pymupdf as fitz

from .placement import glyphs, norm, scan_errors
from .dual_axis import safe_axes
from .quality import compile_doc, inspect_docx, page_blocks, render
from .scan_alignment import text_units


def observe(ir, rendered):
    result = {}
    if len(ir["pages"]) != len(rendered):
        return result
    for j, (page, p) in enumerate(zip(ir["pages"], rendered)):
        if not page.get("aligned"):
            continue
        stream, points = glyphs(p)
        for i, b in enumerate(page_blocks(page)):
            lengths = b.get("line_lengths")
            if not lengths or min(lengths[:-1]) < 10:
                continue
            text = norm("".join(r["text"] for r in b["runs"]))
            start = stream.find(text)
            if (
                start == -1
                or stream.find(text, start + 1) != -1
                or sum(lengths) != len(text)
            ):
                continue
            pts = points[start : start + len(text)]
            actual = [k for k in range(1, len(text)) if pts[k][0] + 8 < pts[k - 1][0]]
            wanted = list(accumulate(lengths))[:-1]
            result[j, i] = (b, text, wanted, actual)
    return result


def adjust(text, wanted, actual, size):
    if len(wanted) != len(actual) or not actual:
        return 0
    if wanted[0] == actual[0] or min(actual[0], wanted[0]) < 10:
        return 0
    start, end = sorted([wanted[0], actual[0]])
    diff = text_units(text[start:end])
    if diff > max(6, wanted[0] * 0.18):
        return 0
    direction = 1 if actual[0] > wanted[0] else -1
    # Use one bounded character-spacing setting for the entire paragraph.
    delta = direction * size * diff / wanted[0]
    return round(20 * min(size * 0.11, max(-0.045 * size, delta))) / 20


def penalty(records, keys):
    return sum(
        sum(abs(x - y) for x, y in zip(records[k][2], records[k][3]))
        + 12 * abs(len(records[k][2]) - len(records[k][3]))
        for k in keys
    )


def fit_wraps(pdf, ir, path, selected, best, history, index, office):
    if not any(b.get("line_lengths") for p in ir["pages"] for b in page_blocks(p)):
        return selected, best
    with fitz.open(selected.with_suffix(".pdf")) as previous:
        before = observe(ir, previous)
        old = scan_errors(ir, previous)
    changes = {}
    for key, (b, text, wanted, actual) in before.items():
        if b.get("tracking"):
            continue
        delta = adjust(
            text, wanted, actual, b["size"] * ir["pages"][key[0]]["scale"][0]
        )
        # A nearly full final line leaves no room for text displaced from
        # the preceding line. Keep that paragraph's original spacing.
        last = b["line_boxes"][-1]
        if delta > 0 and last[2] - last[0] > 0.80 * (b["box"][2] - last[0]):
            continue
        if delta:
            changes[key] = delta
    if not changes:
        return selected, best
    for key, value in changes.items():
        before[key][0]["tracking"] = value
    folder = path.parent / "wrap"
    folder.mkdir()
    other = folder / path.name
    compile_doc(pdf, ir, other)
    inspect_docx(other, ir)
    result = render(other, index, office)
    with fitz.open(other.with_suffix(".pdf")) as trial:
        after = observe(ir, trial)
        new = scan_errors(ir, trial)
    common = old.keys() & new.keys()
    vertical = sum(abs(new[i][1]) - abs(old[i][1]) for i in common) / max(
        len(common), 1
    )
    keys = before.keys() & after.keys()
    old_penalty = penalty(before, before.keys())
    new_penalty = penalty(after, keys) if len(keys) == len(before) else None
    accepted = (
        result["pages"] == best["pages"]
        and result["matched_anchors"] >= best["matched_anchors"]
        and set(result["spill"]) <= set(best["spill"])
        and len(keys) == len(before)
        and safe_axes(old, new)
        and vertical <= 0.35
        and new_penalty < old_penalty
        and all(len(after[k][3]) == len(before[k][3]) for k in changes)
    )
    history.append(
        dict(
            result,
            stage="wrap",
            accepted=accepted,
            paragraphs=len(changes),
            before=old_penalty,
            after=new_penalty,
            vertical_delta=round(vertical, 2),
        )
    )
    if accepted:
        return other, result
    for k in changes:
        before[k][0].pop("tracking")
    return selected, best

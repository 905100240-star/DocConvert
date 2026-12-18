"""Recover measured scan line starts inside a single editable paragraph."""

import unicodedata

import pymupdf as fitz

from .dual_axis import observe as landmarks, objective, safe_axes
from .placement import norm


def soft_wrap(b, text, wanted, actual):
    """Only a measured wrap which borrowed the start of the next source line.

    A short continuation can absorb the borrowed glyphs. A full or missing
    continuation, complex script boundary or uncertain line count is not safe.
    """
    if (
        b.get("method") != "logical_paragraph"
        or len(b.get("runs", ())) != 1
        or b.get("markup")
        or b.get("tabs")
        or len(wanted) != 1
        or len(actual) != 1
        or actual[0] <= wanted[0]
        or len(b.get("line_boxes", ())) != 2
        or not b.get("size")
    ):
        return
    run = b["runs"][0]
    raw = run.get("text", "")
    if (
        run.get("expr")
        or run.get("icon")
        or run.get("pos")
        or norm(raw) != text
        or any(
            unicodedata.category(c).startswith("C")
            or unicodedata.bidirectional(c) in {"R", "AL", "AN"}
            for c in raw
        )
    ):
        return
    first, last = b["line_boxes"]
    em = b["size"]
    if (
        first[3] > last[1]
        or last[1] - first[3] > em
        or first[2] - last[2] < em
        or first[2] - first[0] < (b["box"][2] - b["box"][0]) * 0.85
    ):
        return
    positions = [i for i, c in enumerate(raw) if not c.isspace()]
    if len(positions) != len(text) or not 0 < wanted[0] < actual[0] < len(text):
        return
    k = positions[wanted[0]]
    if (
        norm(raw[:k]) != text[: wanted[0]]
        or norm(raw[k:]) != text[wanted[0] :]
        or unicodedata.category(raw[k]).startswith("M")
        or unicodedata.category(raw[k]) in {"Pe", "Pf"}
        or unicodedata.category(raw[k - 1]) in {"Ps", "Pi"}
    ):
        return
    # Do not split a contiguous alphabetic word or a numeric sequence.
    if (
        raw[k - 1].isalnum()
        and raw[k].isalnum()
        and (
            raw[k - 1].isnumeric()
            and raw[k].isnumeric()
            or any(
                unicodedata.east_asian_width(c) not in {"W", "F"}
                for c in raw[k - 1 : k + 1]
            )
        )
    ):
        return
    return k


def recover_wraps(pdf, ir, path, selected, best, history, index, office):
    from .quality import compile_doc, inspect_docx, page_blocks, render
    from .wrap import observe

    if (
        not selected.with_suffix(".pdf").is_file()
        or ir.get("review")
        or not any(
            p.get("aligned") and any(b.get("line_lengths") for b in page_blocks(p))
            for p in ir["pages"]
        )
    ):
        return selected, best
    with fitz.open(selected.with_suffix(".pdf")) as prior:
        previous = observe(ir, prior)
        old, _ = landmarks(ir, prior)
    proposals = {}
    for key, (b, text, wanted, actual) in previous.items():
        k = soft_wrap(b, text, wanted, actual)
        if k is None or "wrap_at" in b:
            continue
        # Only move a line whose geometry can be checked independently.
        ids = set(b["ids"]) - set(b.get("first_ids", ()))
        if not any(tag[0] == key[0] and tag[-1] in ids for tag in old):
            continue
        proposals[key] = k
    if not proposals:
        return selected, best
    # One bounded retry dropping paragraphs that acquired a spurious extra row.
    for step in range(2):
        accepted = False
        verified = {}
        try:
            for key, k in proposals.items():
                previous[key][0]["wrap_at"] = k
            other = path.parent / f"line-starts-{step}" / path.name
            other.parent.mkdir()
            compile_doc(pdf, ir, other)
            inspect_docx(other, ir)
            result = render(other, index, office)
            with fitz.open(other.with_suffix(".pdf")) as trial:
                after = observe(ir, trial)
                new, _ = landmarks(ir, trial)
            verified = {
                k: v
                for k, v in proposals.items()
                if k in after and after[k][2] == after[k][3]
            }
            common = old.keys() & new.keys()
            before_pt, after_pt = objective(old, common), objective(new, common)
            accepted = (
                result["pages"] == best["pages"]
                and result["matched_anchors"] >= best["matched_anchors"]
                and set(result["spill"]) <= set(best["spill"])
                and len(verified) == len(proposals)
                and all(
                    k in after and after[k][3] == record[3]
                    for k, record in previous.items()
                    if k not in proposals
                )
                and safe_axes(old, new)
                and after_pt < before_pt
            )
            history.append(
                dict(
                    result,
                    stage="line_starts",
                    accepted=accepted,
                    paragraphs=len(proposals),
                    verified=len(verified),
                    before_pt=before_pt,
                    after_pt=after_pt,
                )
            )
            if accepted:
                return other, result
        finally:
            if not accepted:
                for k in proposals:
                    previous[k][0].pop("wrap_at", None)
        if not verified or len(verified) == len(proposals):
            break
        proposals = verified
    return selected, best

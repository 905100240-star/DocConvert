"""Measure by stable source IDs across section boundaries and trial both axes."""

from collections import defaultdict
from math import ceil
from statistics import mean, median

import pymupdf as fitz

from .placement import anchors, image_offsets, leaves, norm
from .write import column_flow


def safe_axes(old, new, tolerance=0.35):
    """Do not trade a missing landmark or a large local shift for a better mean."""
    if not old.keys() <= new.keys():
        return False
    groups = defaultdict(list)
    for k in old:
        # Leading key fields identify a column within a section.
        groups[k[:-1] if isinstance(k, tuple) else None].append(k)
    for keys in groups.values():
        for axis in (0, 1):
            a, b = [
                sorted(abs(float(values[k][axis])) for k in keys)
                for values in (old, new)
            ]
            n = ceil(len(a) * 0.9) - 1
            if (
                mean(b) > mean(a) + tolerance
                or b[n] > a[n] + tolerance
                or b[-1] > a[-1] + tolerance
            ):
                return False
    return True


def objective(values, keys):
    return (
        round(mean(abs(values[k][0]) + abs(values[k][1]) for k in keys), 3)
        if keys
        else 0
    )


def observe(ir, rendered):
    locations = {}
    targets = {}
    if len(rendered) != len(ir["pages"]):
        return locations, targets
    for i, (pg, page) in enumerate(zip(ir["pages"], rendered)):
        if not pg.get("scan") or pg.get("isolated_graphics"):
            continue
        letters = anchors(pg, page)
        photos = image_offsets(pg, page)
        sources = {s["id"]: s for s in pg["source"]}
        lines = {sid: norm(s["text"]) for sid, s in sources.items()}
        # Repeated prefixes are poor evidence for adjusting a specific paragraph.
        unique = {
            sid
            for sid in letters
            if sum(lines[sid][:10] in t for t in lines.values()) == 1
        }
        for k, section in enumerate(pg["sections"]):
            for j, col in enumerate(section["columns"]):
                sequence = list(column_flow(ir, pg, col))
                for pos, b in enumerate(sequence):
                    key = (i, k, j)
                    for v in leaves(b):
                        if v["kind"] == "p":
                            for sid in v["ids"]:
                                if sid in unique:
                                    locations[(*key, sid)] = letters[sid]
                        if v["kind"] == "figure":
                            region = tuple(round(x, 2) for x in v["box"])
                            if region in photos:
                                locations[(*key, region)] = photos[region]
                    if (
                        b["kind"] != "p"
                        or not b.get("ids")
                        or b.get("role") == "heading"
                    ):
                        continue
                    first = b.get("first_ids") or b["ids"][:1]
                    samples = [letters[s] for s in first if s in unique]
                    if (
                        not samples
                        or b.get("align") != "left"
                        or b.get("tabs")
                        or b.get("markup")
                    ):
                        continue
                    if any(r.get("icon") or r.get("expr") for r in b.get("runs", [])):
                        continue
                    if not any(b is orig for orig in col["blocks"]):
                        continue
                    dx, dy = map(median, zip(*samples))
                    gap = (
                        min(24, max(0, b["box"][1] - sequence[pos - 1]["box"][3] - 1))
                        if pos
                        else 0
                    )
                    targets[(*key, pos)] = (
                        b,
                        col["width"],
                        dx,
                        dy,
                        pg.get("spacing", {}).get(f"{k}.{j}.{pos}", gap),
                    )
    return locations, targets


def propose(ir, targets):
    """Reversible edits. Keep paragraph flow and cumulative spacing per column."""
    edits = []
    applied = defaultdict(float)

    def put(obj, key, value):
        value = round(float(value), 2)
        if value != obj.get(key, 0):
            edits.append((obj, key, obj.get(key)))
            obj[key] = value

    for (i, k, j, pos), (b, width, dx, dy, default) in targets.items():
        pg = ir["pages"][i]
        em = b["size"] * pg["scale"][0]
        if em <= 0:
            continue
        # Never pull a landmark across a column or collapse a hanging indent.
        if (
            em / 12 < abs(dx) < min(2 * em, width / 5)
            and "continuation" not in b
            and b.get("indent", 0) >= 0
        ):
            origin = b.get("offset", b.get("indent", 0))
            if 0 <= origin - dx <= width - em:
                put(b, "offset", origin - dx)
                if b.get("indent"):
                    put(b, "indent", 0)
        if len(pg["sections"]) < 2 or pos == 0:
            continue
        # Keep section boundaries fixed. Change only internal paragraph gaps.
        delta = -dy - applied[i, k, j]
        if abs(delta) < em / 8 or abs(delta) > em * 3:
            continue
        ss = pg["scale"][1]
        gap = b.get("before", default)
        trial = max(0, gap + max(-em, min(em, delta)) / ss)
        applied[i, k, j] += (trial - gap) * ss
        put(b, "before", trial)
    return edits


def restore(edits):
    for obj, key, old in reversed(edits):
        if old is None:
            obj.pop(key, None)
        else:
            obj[key] = old


def refine(pdf, ir, path, selected, best, history, index, office):
    from .quality import compile_doc, inspect_docx, render

    if (
        not selected.with_suffix(".pdf").is_file()
        or ir.get("review")
        or not any(p.get("scan") and p.get("source") for p in ir["pages"])
    ):
        return selected, best
    with fitz.open(selected.with_suffix(".pdf")) as prior:
        before, targets = observe(ir, prior)
    edits = propose(ir, targets)
    if not edits:
        return selected, best
    accepted = False
    try:
        candidate = path.parent / "axes" / path.name
        candidate.parent.mkdir()
        compile_doc(pdf, ir, candidate)
        inspect_docx(candidate, ir)
        result = render(candidate, index, office)
        with fitz.open(candidate.with_suffix(".pdf")) as final:
            after, _ = observe(ir, final)
        common = before.keys() & after.keys()
        old = objective(before, common)
        new = objective(after, common)
        accepted = bool(
            result["pages"] == best["pages"]
            and result["matched_anchors"] >= best["matched_anchors"]
            and set(result["spill"]) <= set(best["spill"])
            and safe_axes(before, after)
            and new < old
        )
        history.append(
            dict(
                result,
                stage="axes",
                accepted=accepted,
                anchors=len(common),
                changes=len(edits),
                before_pt=old,
                after_pt=new,
            )
        )
        return (candidate, result) if accepted else (selected, best)
    finally:
        if not accepted:
            restore(edits)

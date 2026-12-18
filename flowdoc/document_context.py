"""Document consensus. Only measured properties travel between pages, never text."""

import re
import unicodedata
from collections import defaultdict
from statistics import median

from .parse import union
from .table_scripts import prepare_table_scripts
from .scan_alignment import align_scans


def running_styles(pages):
    """Require three distinct pages and a single horizontal running line.
    Reject alternating or ambiguous placement instead of choosing a majority side.
    """
    groups = defaultdict(list)
    for pg in pages:
        w, h = pg["width"], pg["height"]
        source = {s["id"]: s for s in pg["source"]}
        for role in ("header", "footer"):
            text = pg.get(role, "")
            ids = pg.get(role + "_ids", [])
            if not ids or not text.strip() or "\n" in text:
                continue
            spans = [source[s] for s in ids]
            if any(
                s.get("vertical")
                or s.get("expr")
                or not s["size"]
                or (s.get("confidence", 1) < 0.9)
                for s in spans
            ):
                continue
            x, y, u, v = union(spans)
            size = median(s["size"] for s in spans)
            margin = pg["margins"][1 if role == "header" else 3]
            # Never convert a side caption to a running head or change pagination.
            if (
                v - y > 2 * size
                or max(s["size"] for s in spans) > 1.3 * min(s["size"] for s in spans)
                or margin < size * 2
                or u - x > w - sum(pg["margins"][::2])
            ):
                continue
            signature = re.sub(
                r"\d+", "#", "".join(unicodedata.normalize("NFC", text).split())
            )
            horizontal = (x + u) / 2 / w
            side = (
                "center"
                if abs(horizontal - 0.5) < size / w
                else "left"
                if horizontal < 0.5
                else "right"
            )
            start = (x if side == "left" else w - u if side == "right" else 0) / w
            edge = (y if role == "header" else h - v) / h
            groups[role, signature, side].append((pg, w / h, size / w, edge, start))
    applied = 0
    for (role, _, side), obs in groups.items():
        if len(obs) < 3:
            continue
        ratio, em, edge, start = [
            median(values) for values in zip(*(o[1:] for o in obs))
        ]
        for pg, r, size, dist, offset in obs:

            def supports(other):
                _, a, b, c, d = other
                return (
                    abs(a / ratio - 1) <= 0.02
                    and abs(b / em - 1) <= 0.12
                    and abs(c - edge) <= em * ratio
                    and abs(d - start) <= em
                )

            if not supports((pg, r, size, dist, offset)):
                continue
            peers = sum(1 for o in obs if supports(o))
            if peers < 3 or peers * 3 < len(obs) * 2:
                continue
            w, h = pg["width"], pg["height"]
            point = em * w
            margin = pg["margins"][1 if role == "header" else 3]
            # Respect the existing body envelope on every individual page.
            if edge * h < 0 or edge * h + point * 1.3 > margin:
                continue
            l, _, right, _ = pg["margins"]
            indent = (
                start * w - (l if side == "left" else right) if side != "center" else 0
            )
            if indent < -point:
                continue
            pg[role + "_style"] = dict(
                size=round(point, 2),
                distance=round(edge * h, 2),
                align=side,
                indent=round(max(0, indent), 2),
                support=peers,
            )
            applied += 1
    return applied


def consensus(pages):
    """Stabilize only small OCR heading-size noise in recurring layouts."""
    groups = defaultdict(list)
    for page in pages:
        if not page["scan"] or page.get("isolated_graphics"):
            continue
        width = page["width"]
        for section in page["sections"]:
            cols = section["columns"]
            for col in cols:
                rows = [
                    b
                    for b in col["blocks"]
                    if b["kind"] == "p"
                    and b.get("size")
                    and not any(
                        r.get("expr") or r.get("icon") for r in b.get("runs", [])
                    )
                ]
                body = [b["size"] for b in rows if b.get("role") == "body"]
                if len(body) < 3:
                    continue
                base = median(body)
                for b in rows:
                    if (
                        b.get("role") != "heading"
                        or b.get("lines", 1) != 1
                        or b["size"] <= base
                    ):
                        continue
                    key = (len(cols), b.get("heading_level"), b.get("align"))
                    groups[key].append(
                        (
                            page["number"],
                            b,
                            base,
                            col["width"] / width,
                            width / page["height"],
                            b["size"] / base,
                        )
                    )
    changed = 0
    for records in groups.values():
        if len({r[0] for r in records}) < 3:
            continue
        # Per-page medians prevent a dense contents page from dominating.
        by_page = defaultdict(list)
        for n, b, base, frac, ratio, height in records:
            by_page[n].append((frac, ratio, height))
        medians = [tuple(map(median, zip(*rows))) for rows in by_page.values()]
        f, r, h = map(median, zip(*medians))
        if any(
            abs(a - f) > 0.05 or abs(z / r - 1) > 0.02 or abs(y / h - 1) > 0.10
            for a, z, y in medians
        ):
            continue
        for n, b, base, frac, ratio, height in records:
            if abs(height / h - 1) > 0.10 or abs(frac - f) > 0.05:
                continue
            # Never enlarge a line beyond its measured space.
            target = min(b["size"], base * h)
            if round(target * 2) < round(b["size"] * 2):
                b["size_before_consensus"] = b["size"]
                b["size"] = round(target, 2)
                changed += 1
    return changed


def finalize(ir, pdf, *, measured):
    if not ir.get("review") and pdf is not None:
        from .native_flow import regular_flow

        for pg in ir["pages"]:
            if not pg.get("scan") and pg.get("sections"):
                regular_flow(pg, pdf[pg["number"] - 1])
    prepare = prepare_table_scripts(ir)
    align_scans(ir, pdf, measured=measured)
    if not ir.get("review"):
        pages = ir["pages"]
        ir["document_context"] = dict(
            running_styles=running_styles(pages),
            heading_adjustments=consensus(pages),
            script_cells=prepare,
        )

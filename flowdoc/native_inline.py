"""Restore native inline symbols and scripts without recognizing a second copy."""

import re
from collections import Counter
from statistics import median

from .parse import inside, overlap, union
from .quality import math_symbols
from .regions import scripts


def restore_inline(layout, spans, claimed, objects):
    protected = [b["box"] for b in objects]
    for d in layout:
        box = d["box"]
        if (
            d["type"] != "inline_formula"
            or d["score"] < 0.71
            or any(overlap(box, b) > 0.12 for b in protected)
        ):
            continue
        parts = sorted((s for s in spans if inside(s, box)), key=lambda x: x["box"][0])
        if not 2 <= len(parts) <= 40 or any(
            s["source"] != "pdf"
            or s.get("expr")
            or s.get("vertical")
            or s["id"] in claimed
            or re.search(r"[一-鿿\[\]{}_^√∑�]", s["text"])
            for s in parts
        ):
            continue
        # Exclude the external bounds of argmin/argmax from the following norm.
        for i, p in enumerate(parts):
            if (
                p["text"].strip() == "∥"
                and i
                and all(s["size"] < p["size"] * 0.8 for s in parts[:i])
            ):
                parts = parts[i:]
                break
        while parts and parts[-1]["text"].strip() in (".", ",", ";", ":"):
            parts.pop()
        if len(parts) < 2:
            continue
        size = max(s["size"] for s in parts)
        baseline = [s["y"] for s in parts if s["size"] >= size * 0.86]
        if max(baseline) - min(baseline) > size * 0.25:
            continue
        expr = scripts(parts)
        if (
            not re.search(r"[_^]\{|[∈∥=]", expr)
            or expr.count("(") != expr.count(")")
            or expr.count("∥") % 2
        ):
            continue
        if expr.endswith(("=", "+", "-", "∈")) or re.search(
            r"[a-zA-Z]{5}", re.sub(r"[_^]\{[^{}]*\}", "", expr)
        ):
            continue
        if any(
            len(v) > 10 or not re.fullmatch(r"[\w+−\-]+", v)
            for v in re.findall(r"[_^]\{(.*?)\}", expr)
        ):
            continue
        if any(
            a["box"][2] + size * 1.1 < b["box"][0] for a, b in zip(parts, parts[1:])
        ):
            continue
        text = "".join(s["text"] for s in parts)
        if Counter(math_symbols(expr)) != Counter("".join(text.split())):
            continue
        mid = dict(
            parts[0],
            box=union(parts),
            y=median(baseline),
            size=size,
            expr=expr,
            method="native_inline",
            text=text,
            initial=parts,
        )
        idx = min(spans.index(s) for s in parts)
        for s in parts:
            spans.remove(s)
        spans.insert(idx, mid)

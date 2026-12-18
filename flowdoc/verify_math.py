"""Local evidence checks for small signs, detached exponents and inline equations."""

import re
from collections import Counter

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_context import DETAIL_PX, GRID_PX, INK_PIXELS, expand, linear, sample
from .math_scan import normalize_latex
from .math_segments import explicit_runs, uncertain_baseline
from .parse import overlap, union
from .quality import math_symbols
from .scan_math_regions import components, extent


def expressions(t):
    """Compatibility view for a single formula embedded in prose."""
    parts = prose_tokens(t)
    if not parts or sum("expr" in p for p in parts) != 1:
        return
    pos = next(i for i, p in enumerate(parts) if "expr" in p)
    return (
        "".join(p["text"] for p in parts[:pos]),
        parts[pos]["expr"],
        "".join(p["text"] for p in parts[pos + 1 :]),
    )


def prose_tokens(text):
    # A partially flattened line must reach the independent optical passes.
    if uncertain_baseline(text):
        return
    if re.search(r"\d\s*[A-Za-z][⁰¹²³⁴⁵⁶⁷⁸⁹]", text):
        # A scalar followed by a single raised unit often denotes a quantity.
        # Require independent recognition rather than assuming an equation.
        return
    return _compact_runs(text) or explicit_runs(text)


def _compact_runs(text):
    """Keep each prose connector and split out only complete algebraic clauses."""
    # Preserve the original connectors (including spaces) and never infer
    # a formula from an introductory word. Only self-contained clauses with
    # raised glyphs or multiple mathematical assignments can qualify.
    label = re.match(r"^\s*[（(]\d{1,2}[)）]", text)
    if not label:
        return
    parts = [dict(text=label[0])]
    chunk = re.compile(r"[a-zA-Z0-9()（）²³⁴⁵⁶⁷⁸⁹=+−\-×÷·.,，]+")
    end = label.end()
    for m in chunk.finditer(text, end):
        raw = m[0].rstrip(".,，")
        if not raw:
            continue
        # Reject units, identifiers, damaged superscripts and incomplete clauses.
        token = re.sub(
            r"([a-zA-Z)）])([²³⁴⁵⁶⁷⁸⁹])",
            lambda x: x[1] + "^{" + linear(x[2]) + "}",
            raw,
        )
        val = linear(token)
        plain = re.sub(r"\^\{[2-9]\}", "", val)
        sides = plain.split(",")
        valid = (
            re.fullmatch(r"[a-zA-Z0-9.,，=+−\-×÷·()（）²³⁴⁵⁶⁷⁸⁹]{3,55}", raw)
            and not re.search("[²³⁴⁵⁶⁷⁸⁹]", token)
            and not raw.endswith(".")
            and not re.search(
                r"[a-zA-Z]{3}|[+\-×÷·=,(][)×÷·+=,]|\)[\d(]|(?<!\d)\.|\.(?!\d)", plain
            )
            and (
                ("^" in val and len(sides) == 1 and "=" not in val)
                or (
                    len(sides) <= 4
                    and all(
                        re.fullmatch(r"[a-zA-Z0-9()+\-×÷·]{1,24}=-?\d+(?:\.\d+)?", v)
                        for v in sides
                    )
                )
            )
            and all(
                re.search(r"[a-zA-Z]", v) and re.search(r"[+\-×÷·=]", v) for v in sides
            )
            and re.fullmatch(r"[\w(+\-][\w()=,+\-×÷·.]*[\w)]", plain)
        )
        depth = 0
        for ch in plain:
            depth += (ch == "(") - (ch == ")")
            if depth < 0:
                break
        # Keep a standalone measurement, key=value or a word unchanged.
        if not valid or depth or ("^" not in val and len(sides) < 2):
            continue
        if len(sides) == 1 and not re.search(r"[+×÷·=-]", plain):
            continue
        # Do not drop non-ASCII variables from the left of an operator.
        if raw[0] in "+−-" and m.start() and text[m.start() - 1].isalpha():
            continue
        separator = text[end : m.start()]
        if separator:
            if "expr" in parts[-1]:
                parts.append(dict(text=separator))
            else:
                parts[-1]["text"] += separator
        parts.append(dict(text=math_symbols(val), expr=val))
        end = m.start() + len(raw)
    if end < len(text):
        parts.append(dict(text=text[end:]))
    if not any("expr" in p for p in parts):
        return
    # A partial success must not mark a damaged neighbouring formula as
    # resolved and prevent the independent image pass from seeing it.
    if any("expr" not in p and re.search(r"[=×÷·²³⁴⁵⁶⁷⁸⁹]", p["text"]) for p in parts):
        return
    if parts[0]["text"] == label[0] and "expr" in parts[1]:
        prefix = parts.pop(0)["text"]
        parts[0]["text"] = prefix + parts[0]["text"]
        parts[0]["expr"] = linear(prefix) + parts[0]["expr"]
    return parts


def contrast_read(page, box, models, *, signed_powers=False):
    """Re-read selected crops in two views. Retain the full candidate trace."""
    readings = []
    region = fitz.Rect(box) & page.rect
    if region.is_empty:
        return []
    # Optical formula crops use the physical-resolution presets (288 and
    # 360 dpi), bounded by per-crop sample density and allocation limits.
    budget = (INK_PIXELS / region.get_area()) ** 0.5
    for dpi, border, dark in ((288, 0.09, True), (360, 0.21, True), (288, 0.09, False)):
        scale = min(dpi / 72, budget, DETAIL_PX / region.height)
        if scale * region.height < 8:
            return []
        rgb = raster(page, region, scale)
        if dark:
            rgb = np.repeat(rgb.min(axis=2)[:, :, None], 3, axis=2)
        pad = max(2, int(rgb.shape[0] * border))
        img = cv2.copyMakeBorder(
            rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
        )
        tex, q = models.formula(img)
        val = normalize_latex(tex, signed_powers=signed_powers)
        if val and q >= 0.91:
            readings.append(
                dict(
                    expr=val.rstrip(".;"),
                    score=q,
                    view="dark" if dark else "rgb",
                    scale=scale,
                )
            )
    return readings


def corroborated(s, candidates, rec):
    """Require a matching OCR observation, not just a second decoder vote."""
    votes = Counter(v["expr"] for v in candidates if v["view"] == "dark")
    if not votes or votes.most_common(1)[0][1] != 2:
        return
    val = votes.most_common(1)[0][0]
    if not re.fullmatch(r"[a-zA-Z0-9()+\-×÷·.^{}=]+", val):
        return
    new = linear(math_symbols(val))
    if s.get("expr"):
        old = s["expr"]
        # The superscript positions, bases, labels, and every other operator
        # must match. Only a faint + stroke can change a recognized minus.
        if len(old) != len(val) or [(a, b) for a, b in zip(old, val) if a != b] != [
            ("-", "+")
        ]:
            return
        prior = [
            linear(v["text"])
            for v in s.get("initial", [])
            if v.get("confidence", 0) >= 0.85
        ]
        if new in prior or any(q >= 0.87 and linear(t) == new for t, q in rec):
            return val
    else:
        raw = linear(s["text"]).replace("＊", "*")
        if not re.fullmatch(r"\(\d{1,2}\)[a-zA-Z0-9()+\-*·=]+", raw):
            return
        # Superscript damage is frequently transcribed as asterisks.
        masked = re.sub(r"\^\{[1-9]\}", "*", val)
        if (
            raw == masked
            and "*" in masked
            and (
                any(r["view"] == "rgb" and r["expr"] == val for r in candidates)
                or any(q >= 0.84 and linear(t) == new for t, q in rec)
            )
        ):
            return val


def detached_exponents(page, spans, protected, models, issues):
    """Confirm exponents on labelled exercises whose baseline OCR was flattened."""
    budget = 6
    for s in list(spans):
        if not budget:
            break
        if (
            s not in spans
            or s["source"] != "ocr"
            or s.get("expr")
            or s.get("parts")
            or s.get("vertical")
        ):
            continue
        label = linear(s["text"])
        if not re.match(r"^\(\d{1,2}\)", label) or s["text"].rstrip().endswith(
            (".", "。", ";", "；")
        ):
            continue
        group = [s]
        if re.fullmatch(r"\(\d{1,2}\)", label):
            x, y, u, v = s["box"]
            options = [
                t
                for t in spans
                if t["source"] == "ocr"
                and not t.get("expr")
                and not t.get("parts")
                and not t.get("vertical")
                and t["confidence"] < 0.86
                and not t["text"].rstrip().endswith((".", "。", ";", "；"))
                and 0 <= t["box"][0] - u <= 0.85 * (v - y)
                and abs(sum(t["box"][1::2]) - y - v) < 0.45 * (v - y)
                and re.fullmatch(r"[0-9a-zA-Z×÷·+-]{6,35}", linear(t["text"]))
                and re.search(r"[×÷]", t["text"])
            ]
            if len(options) != 1:
                continue
            group += options
        else:
            body = label[label.index(")") + 1 :]
            if not (
                re.fullmatch(r"[a-zA-Z0-9+×÷·-]+", body)
                and re.search(r"\d[a-zA-Z]", body)
                and re.search("[+-]", body)
            ):
                continue
        box = union(group)
        r = fitz.Rect(box)
        if (
            r.is_empty
            or not page.rect.contains(r)
            or not 1 < r.width / r.height <= 100
            or any(overlap(box, b) > 0.45 for b in protected)
            or any(t not in group and overlap(t["box"], box) > 0.1 for t in spans)
        ):
            continue
        budget -= 1
        ink = extent(
            components(page, expand(r, r.height), DETAIL_PX / r.height, unit=r.height)
        )
        if ink.is_empty:
            continue
        readings = contrast_read(page, ink, models, signed_powers=True)
        values = [v["expr"] for v in readings if v["view"] == "dark"]
        if len(values) != 2 or values[0] != values[1]:
            continue
        val = values[0]
        if not re.search(r"\^\{\w+[+-]\w+\}", val) or not re.fullmatch(
            r"\(\d{1,2}\)[a-zA-Z0-9×÷·^{}+-]+", val
        ):
            continue
        target = math_symbols(val)
        if (len(group) == 1 and target != label) or (
            len(group) > 1 and not val.startswith(label)
        ):
            continue
        rec = [
            models.recognize(sample(page, ink, pixels=px, margin=0))
            for px in (GRID_PX, DETAIL_PX)
        ]
        if not any(q >= 0.90 and linear(t) == target for t, q in rec):
            continue
        original = [t.copy() for t in group]
        for t in group[1:]:
            spans.remove(t)
        s.update(
            text=target,
            expr=val,
            box=box,
            method="verified_math",
            confidence=min(v["score"] for v in readings if v["expr"] == val),
            initial=original,
            verification=dict(candidates=readings, ocr=rec, selected=val),
        )
        issues.append(dict(page=page.number + 1, code="verified_math", box=box))


def verify_expressions(page, spans, layout, models, issues):
    protected = [
        d["box"]
        for d in layout
        if d["type"] in ("table", "image", "chart") and d["score"] > 0.6
    ]
    detached_exponents(page, spans, protected, models, issues)
    budget = 18
    for s in spans:
        if s.get("expr") and re.search(r"\d[.,]{2,}\d", s["expr"]):
            issues.append(
                dict(
                    page=page.number + 1,
                    code="math_uncertain",
                    box=s["box"],
                    reason="ambiguous_separator",
                )
            )
        if (
            s["source"] != "ocr"
            or s.get("parts")
            or s.get("vertical")
            or s.get("system")
            or s.get("method")
            in (
                "worked_math",
                "prose_slots",
                "numbered_slots",
                "mixed_powers",
                "verified_math",
            )
            or any(overlap(s["box"], b) > 0.55 for b in protected)
        ):
            continue
        r = fitz.Rect(s["box"])
        if r.is_empty or not page.rect.contains(r):
            continue
        text = s["text"]
        expr = s.get("expr")
        if (
            not expr
            and ("=" in text or re.search("[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ]", text))
            and s["confidence"] >= 0.87
        ):
            spans_out = prose_tokens(text)
            # A standalone expression lacks surrounding prose as independent
            # segmentation evidence. Leave uncertain lines to the image passes.
            if spans_out and len(spans_out) == 1 and s["confidence"] < 0.95:
                spans_out = None
            if spans_out:
                initial = [s.copy()]
                if any(re.search(r"\d[*＊°\"]", v["text"]) for v in spans_out):
                    issues.append(
                        dict(
                            page=page.number + 1,
                            code="math_uncertain",
                            box=s["box"],
                            reason="ambiguous_script",
                        )
                    )
                s.update(
                    text="".join(v["text"] for v in spans_out),
                    method="inline_algebra",
                    parts=spans_out,
                    initial=initial,
                )
                issues.append(
                    dict(page=page.number + 1, code="inline_algebra", box=s["box"])
                )
                continue
        if expr:
            if "-" not in expr or "/" in expr or len(expr) > 60:
                continue
            initial = [linear(v["text"]) for v in s.get("initial", [])]
            if (
                not any(t.count("+") > expr.count("+") for t in initial)
                and "^{" not in expr
            ):
                continue
        elif not re.match(r"^[（(]\d{1,2}[)）].*[a-zA-Z][*＊]", linear(text)):
            continue
        if budget <= 0:
            break
        budget -= 1
        readings = contrast_read(page, r, models)
        if not readings or all(v["expr"] == expr for v in readings):
            continue
        rec = [
            models.recognize(sample(page, r, pixels=px, margin=0))
            for px in (GRID_PX, DETAIL_PX)
        ]
        selected = corroborated(s, readings, rec)
        s["verification"] = dict(candidates=readings, ocr=rec, selected=selected)
        if not selected:
            issues.append(
                dict(page=page.number + 1, code="math_uncertain", box=s["box"])
            )
            continue
        initial = {k: v for k, v in s.items() if k != "verification"}
        tail = text[-1] if text[-1] in ".;；。" else ""
        value = selected + tail
        s.update(
            text=math_symbols(value),
            expr=value,
            initial=[initial],
            method="verified_math",
            confidence=min(v["score"] for v in readings if v["expr"] == selected),
        )
        s.pop("latex", None)
        issues.append(dict(page=page.number + 1, code="verified_math", box=s["box"]))

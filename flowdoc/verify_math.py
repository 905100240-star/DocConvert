"""Local evidence checks for small signs, detached exponents and inline equations."""

import re
import unicodedata
from collections import Counter

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_scan import normalize_latex
from .parse import overlap, union
from .quality import math_symbols
from .scan_math_regions import components, extent


def linear(t):
    t = unicodedata.normalize("NFKC", t)
    return "".join(t.split()).translate(str.maketrans("−—﹣", "---")).rstrip(".;。；")


def expressions(t):
    """Split only unambiguous algebra in prose. Do not infer any missing digits."""
    text = "".join(t.split())
    m = re.fullmatch(
        r"([（(]\d{1,2}[)）][一-鿿]{1,6}[：:]?)([a-zA-Z0-9.,，=+−\-×÷()（）]{6,48})([,，][一-鿿].{0,30})",
        text,
    )
    if m:
        pre, raw, end = m.groups()
        val = linear(raw)
        sides = val.split(",")
        if 2 <= len(sides) <= 4 and all(
            re.fullmatch(r"[a-zA-Z0-9()+\-×÷]{1,16}=-?\d+(?:\.\d+)?", v)
            and re.search(r"[a-zA-Z]", v)
            and v.count("(") == v.count(")")
            for v in sides
        ):
            return pre, val, end
    m = re.fullmatch(
        r"([（(]\d{1,2}[)）][()（）a-zA-Z0-9²³⁴⁵⁶⁷⁸⁹+−—\-×÷·]{3,35})([一-鿿]{1,6}[。.；;:：?？]?)",
        text,
    )
    if m and re.search("[²³⁴⁵⁶⁷⁸⁹]", m[1]) and re.search("[a-zA-Z]", m[1]):
        expr = re.sub(
            r"([a-zA-Z)）])([²³⁴⁵⁶⁷⁸⁹])",
            lambda x: x[1] + "^{" + linear(x[2]) + "}",
            m[1],
        )
        if not re.search("[²³⁴⁵⁶⁷⁸⁹]", expr) and linear(expr).count("(") == linear(
            expr
        ).count(")"):
            return "", linear(expr), m[2]
    return None


def prose_tokens(text):
    """Keep each prose connector and split out only complete algebraic clauses."""
    text = "".join(text.split())
    match = re.match(
        r"^[（(]\d{1,2}[)）](?:已知|若|设|求|计算|化简|当|试求)[：:]?", text
    )
    if not match or len(text) > 124:
        return
    parts = [dict(text=match[0])]
    for raw in re.split(r"([,，]?[一-鿿]+[,:：，]?)", text[match.end() :]):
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
        if valid and depth == 0:
            parts.append(dict(text=math_symbols(val), expr=val))
        elif "expr" in parts[-1]:
            parts.append(dict(text=raw))
        else:
            parts[-1]["text"] += raw
    if any("expr" in p for p in parts):
        return parts


def contrast_read(page, box, models, *, signed_powers=False):
    """Re-read selected crops in two views. Retain the full candidate trace."""
    readings = []
    for scale, border, dark in ((4, 0.09, True), (5, 0.21, True), (4, 0.09, False)):
        rgb = raster(page, box, scale)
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
        elif not re.fullmatch(r"\(\d{1,2}\)\d{2,5}[a-zA-Z][+-]\d{1,3}[a-zA-Z]?", label):
            continue
        box = union(group)
        r = fitz.Rect(box)
        if (
            r.height < 5
            or r.height > 36
            or r.width > 250
            or any(overlap(box, b) > 0.45 for b in protected)
            or any(t not in group and overlap(t["box"], box) > 0.1 for t in spans)
        ):
            continue
        budget -= 1
        ink = extent(components(page, r + (-1, -3, 2, 1)))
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
        rec = [models.recognize(raster(page, ink, z)) for z in (4, 6)]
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
        if (
            r.width < 10
            or r.height < 3
            or r.get_area() > 30000
            or not page.rect.contains(r)
        ):
            continue
        text = s["text"]
        expr = s.get("expr")
        if (
            not expr
            and ("=" in text or re.search("[²³⁴⁵⁶⁷⁸⁹]", text))
            and s["confidence"] >= 0.87
        ):
            spans_out = prose_tokens(text)
            simple = (
                expressions(text) if not spans_out and s["confidence"] >= 0.88 else None
            )
            if simple:
                prefix, val, suffix = simple
                spans_out = [
                    v
                    for v in (
                        dict(text=prefix),
                        dict(text=math_symbols(val), expr=val),
                        dict(text=suffix),
                    )
                    if v["text"]
                ]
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
        rec = [models.recognize(raster(page, r, z)) for z in (4, 6)]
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

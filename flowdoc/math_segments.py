"""Conservative segment projection. No prose is emitted by a formula decoder."""

import re
import unicodedata

from .math_context import linear
from .quality import math_symbols

# Single-letter variables, not words, measurements or arbitrary TeX.
_LETTER = r"A-Za-zΑ-Ωα-ω"
_RUN = re.compile(
    rf"(?:[{_LETTER}0-9⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ⁺⁻()（）=+−\-×÷·,，]"
    r"|(?<=[(（=+−\-×÷·,，])[ \t]+|[ \t]+(?=[)）=+−\-×÷·,，]))+"
)
_SUP = re.compile("[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ⁺⁻]+")
_LABEL = re.compile(r"^\s*[（(]\d+[)）]")


def uncertain_baseline(text):
    """A base followed by a plain digit could have a flattened sub/superscript.

    Skip a leading list marker. Never compatibility-fold superscript digits
    before the test, or intact scripts and baseline digits become identical.
    """
    label = _LABEL.match(text)
    body = text[label.end() :] if label else text
    return bool(_SUP.search(body) and re.search(rf"[{_LETTER})）]\d", body))


def explicit_runs(text):
    """Lift printed superscript runs without deriving any missing character.

    Preserve whitespace in surrounding prose. Match only whole mathematical
    clauses; a detached number, quantity, name or sign is not a clause.
    """
    label = _LABEL.match(text)
    cursor = 0
    parts = []
    for m in _RUN.finditer(text, label.end() if label else 0):
        raw = m[0].strip(" \t,，")
        if not _SUP.search(raw) or re.search(r"\d\s*[A-Za-z][⁰¹²³⁴⁵⁶⁷⁸⁹]", raw):
            # Isolated scalar followed by a raised unit is a measurement risk.
            continue
        a = m.start() + m[0].index(raw)
        b = a + len(raw)
        if re.search(rf"[{_LETTER}]{{3}}|\d\s+\d", raw):
            continue
        if re.search(rf"[{_LETTER}]\s+[{_LETTER}]", raw):
            continue
        if (a and text[a - 1] in "/%$*^_[]") or (
            b < len(text) and text[b] in "/%$*^_[]"
        ):
            continue
        if re.search(r"\d[，,]\d", raw):
            continue
        expr = linear(_SUP.sub(lambda x: "^{" + linear(x[0]) + "}", raw))
        # The same digits must remain at the same attachment points.
        base = re.sub(
            rf"(?<=[{_LETTER}\d)])\^\{{-?[0-9n]+(?:[+-][0-9n]+)*\}}", "", expr
        )
        if any(c in base for c in "^{}"):
            continue
        if not re.search(rf"[{_LETTER}]", base) or base.endswith(("-", "+", "=")):
            continue
        if re.search(rf"[{_LETTER}]{{2}}(?=\^)", expr):
            continue
        if not label and (expr.count("^{") < 2 or re.search(r"\d\s+[A-Za-z]", raw)):
            continue
        clauses = base.split(",")
        if not all(
            re.fullmatch(
                rf"[-(0-9{_LETTER}][0-9{_LETTER}()+×÷·=\-]*[0-9{_LETTER})]", part
            )
            and re.search(rf"[{_LETTER})0-9][+×÷·=\-]", part)
            and not re.search(r"[(=+×÷·\-][)=+×÷·]", part)
            and part.count("=") <= 1
            for part in clauses
        ):
            continue
        depth = 0
        for ch in base:
            depth += (ch == "(") - (ch == ")")
            if depth < 0 or (depth and ch == ","):
                break
        if depth:
            continue
        if label and a == label.end():
            expr = linear(label[0]) + expr
            a = 0
        if cursor < a:
            parts.append(dict(text=text[cursor:a]))
        parts.append(dict(text=math_symbols(expr), expr=expr))
        cursor = b
    if not parts:
        return
    if cursor < len(text):
        parts.append(dict(text=text[cursor:]))
    # Incomplete neighbouring math must still be available to optical passes.
    if any(
        not p.get("expr") and re.search(r"[=×÷·^*⁰¹²³⁴⁵⁶⁷⁸⁹]", p["text"]) for p in parts
    ):
        return
    return parts


def raised_support(expr, reading, components, box):
    """Each exponent must occupy the upper band above its local base.

    Recognition positions are CTC peaks, not glyph boundaries. Require the
    lower edge of the exponent ink to clear the lower part of the base. A
    weak peak or detached dot cannot by itself certify a raised run.
    """
    text, confidence, peaks = reading
    if confidence < 0.90 or len(peaks) != len(text):
        return False
    sequence = "".join(linear(c) or c for c in text if not c.isspace())
    positions = [box.x0 + p * box.width for c, p in zip(text, peaks) if not c.isspace()]
    if len(sequence) != len(positions):
        return False
    glyphs = math_symbols(expr)
    at = sequence.find(glyphs)
    if at < 0 or sequence.find(glyphs, at + 1) >= 0:
        return False
    em = box.height

    def group(i, j):
        left = (positions[i - 1] + positions[i]) / 2 if i else box.x0
        right = (positions[j - 1] + positions[j]) / 2 if j < len(positions) else box.x1
        return [
            c
            for c in components
            if left <= (c.x0 + c.x1) / 2 < right and c.height >= em / 8
        ]

    for m in re.finditer(r"\^\{([^{}]+)\}", expr):
        i = at + len(math_symbols(expr[: m.start()]))
        if i <= at:
            return False
        base = group(i - 1, i)
        exponent = group(i, i + len(m[1]))
        if not base or not exponent:
            return False
        bottom = max(c.y1 for c in base)
        if bottom - max(c.y1 for c in exponent) < em / 5:
            return False
    return True


def verified_segments(raw, parts, peers, readings, components, box):
    """Keep only unchanged, independently confirmed, self-contained math runs.

    Both structured decoders must agree on the entire exponent tree. Another
    text read must contain the same glyphs, and the source must identify a
    unique run. All other characters, including unverified clauses, pass
    through verbatim. No matching across unknown characters or unit symbols.
    """
    normalized = []
    indices = []
    for i, c in enumerate(raw):
        if c.isspace():
            continue
        decomposition = unicodedata.decomposition(c)
        glyph = linear(c) if decomposition.startswith(("<wide>", "<super>")) else c
        if c == "−":
            glyph = "-"
        if len(glyph) != 1:
            glyph = c
        normalized.append(glyph)
        indices.append(i)
    source = "".join(normalized)
    supported = {
        p["expr"]
        for other, q in peers
        if q >= 0.85 and other
        for p in other
        if p.get("expr")
    }
    if not supported:
        return
    selected = []
    cursor = 0
    for p in parts:
        expr = p.get("expr", "")
        if (
            not expr
            or expr not in supported
            or "^{" not in expr
            or re.search(r"[/÷\[\]]", expr)
            or not re.search(r"[=+×·-]", expr)
            or not re.search(r"[A-Za-z]", expr)
        ):
            continue
        glyphs = math_symbols(expr)
        start = source.find(glyphs)
        if start < 0 or source.find(glyphs, start + 1) >= 0:
            continue
        stop = start + len(glyphs)
        if any(
            re.match(r"[A-Za-z0-9*/^_+\-=×÷·()²³⁴⁵⁶⁷⁸⁹]", c)
            for c in (source[max(0, start - 1) : start], source[stop : stop + 1])
        ):
            continue
        a, b = indices[start], indices[stop - 1] + 1
        if a < cursor or re.search(r"\d\s+\d", raw[a:b]):
            continue
        # A literal superscript is protected even if flattening hides its position.
        if any(unicodedata.decomposition(c).startswith("<super>") for c in raw[a:b]):
            if linear(_SUP.sub(lambda m: "^{" + linear(m[0]) + "}", raw[a:b])) != expr:
                continue
        if not any(
            raised_support(expr, reading, components, box) for reading in readings
        ):
            continue
        if a > cursor:
            selected.append(dict(text=raw[cursor:a]))
        selected.append(dict(text=glyphs, expr=expr))
        cursor = b
    if not selected:
        return
    if cursor < len(raw):
        selected.append(dict(text=raw[cursor:]))
    return selected

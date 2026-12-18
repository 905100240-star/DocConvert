"""Preserve compound bases when compiling editable Word mathematics."""

import re
from collections import Counter
from docx.oxml.ns import qn

# Input is the engine's bounded internal notation, never arbitrary TeX.
_SCRIPT = re.compile(r"(?:_\{([^{}]+)\}(?:\^\{([^{}]+)\})?|\^\{([^{}]+)\})")
_RATIO = re.compile(r"\[[^\[\]/]+/[^\[\]/]+\]")


def grouped_scripts(text):
    """Locate balanced groups followed by a script, without guessing scope.

    Treat each fraction as an atom here. Its arguments are separately
    compiled by the fraction writer. Non-balanced groups retain old handling.
    """
    out = {}
    stack = []
    i = 0
    while i < len(text):
        frac = _RATIO.match(text, i)
        if frac:
            start = i
            i = frac.end()
        elif text[i] == "(":
            if len(stack) >= 64:
                return {}
            stack.append(i)
            i += 1
            continue
        elif text[i] == ")" and stack:
            start = stack.pop()
            i += 1
            if not text[start + 1 : i - 1].strip():
                continue
        else:
            i += 1
            continue
        tail = _SCRIPT.match(text, i)
        if tail:
            out[start] = (text[start:i], tail[1], tail[2] or tail[3], tail.end())
    return out


def verify_bases(math, expressions):
    """Check grouping in the XML tree, even if all characters survived."""
    from .table_verify import _notation

    expected = Counter()
    for expr in expressions:
        for group, sub, sup, _ in grouped_scripts(expr).values():
            expected[
                "".join(group.split()),
                "".join((sub or "").split()),
                "".join((sup or "").split()),
            ] += 1
    if not expected:
        return 0
    actual = Counter()
    for item in math:
        for node in item.iter(qn("m:sSup"), qn("m:sSub"), qn("m:sSubSup")):

            def field(name):
                child = node.find(qn("m:" + name))
                if child is None:
                    return ""
                return "".join("".join(map(_notation, child)).split())

            base = field("e")
            if base.startswith(("(", "[")):
                actual[base, field("sub"), field("sup")] += 1
    if expected - actual:
        raise ValueError("A compound math base lost its scope during export")
    return expected.total()

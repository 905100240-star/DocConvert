"""Re-read ambiguous, labelled algebra lines. Only corroborated parts enter Word."""

import re

import pymupdf as fitz

from .inference import raster
from .math_scan import normalize_latex
from .parse import overlap, rounded
from .quality import math_symbols
from .scan_math_regions import components, stacks
from .verify_math import linear

LABEL = re.compile(r"^\(\d{1,2}\)")
MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]")
FRACTION = re.compile(r"\[(\d{1,3})/(\d{1,3})\]")


def split_line(text):
    """Read only closed math delimiters and short prose. Reject unsupported syntax."""
    parts = []
    end = 0
    for m in MATH.finditer(text):
        prose = "".join(text[end : m.start()].split())
        expr = normalize_latex((m[1] or m[2]).replace("~", " "), signed_powers=True)
        if not expr or expr[-1] in "+-×÷·=,":
            return
        if not re.fullmatch(r"[a-zA-Z0-9+·,=()÷×^{}-]+", FRACTION.sub("1", expr)):
            return
        if prose and linear(prose) == "," and parts and "expr" in parts[-1]:
            expr = parts.pop()["expr"] + "," + expr
        elif prose:
            if not re.fullmatch(
                r"(?:\(\d{1,2}\))?[,，]?[一-鿿]{0,8}[：:]?", linear(prose)
            ):
                return
            parts.append(dict(text=prose))
        parts.append(dict(text=math_symbols(expr), expr=expr))
        end = m.end()
    if not parts:
        return
    tail = "".join(text[end:].split())
    if tail:
        if not re.fullmatch(r"[一-鿿]{1,8}[。.]?", tail):
            return
        parts.append(dict(text=tail))
    if (
        len(parts) > 1
        and LABEL.fullmatch(linear(parts[0]["text"]))
        and "expr" in parts[1]
    ):
        prefix = linear(parts.pop(0)["text"])
        parts[0]["expr"] = prefix + parts[0]["expr"]
        parts[0]["text"] = math_symbols(parts[0]["expr"])
    return parts


def agrees_with_line(raw, rec, parts):
    """Independent OCR must confirm all prose, the label and linear math tokens."""
    source = linear(raw)
    annotated = linear("".join(p.get("expr", p["text"]) for p in parts))
    label = LABEL.match(source)
    if not label or not annotated.startswith(label[0]) or "^{" not in annotated:
        return False
    if re.findall(r"[一-鿿]+", source) != re.findall(r"[一-鿿]+", annotated):
        return False
    if re.findall(r"[=+÷×·-]", source) != re.findall(r"[=+÷×·-]", annotated):
        return False
    # Do not allow a digit to move between two equalities, or a model
    # to change a coefficient that was already present in the source line.
    for left, right in zip(source.split("=")[1:], annotated.split("=")[1:], strict=True):
        literal = re.match(r"-?\d+", left)
        if literal and not re.match(re.escape(literal[0])+r"(?!\d)", right):
            return False
    digits = iter(re.findall(r"\d+", annotated))
    if not all(n in digits for n in re.findall(r"\d+", linear(raw.replace("㎡","m")))):
        return False
    # The line recognizer can see a stacked fraction as an isolated glyph.
    # Only these slots can be ignored, and each stack is verified separately.
    if len(FRACTION.findall(annotated)) > 4:
        return False
    has_stack = bool(FRACTION.search(annotated))
    stem = re.sub(r"\^\{([^{}]+)\}", r"\1", annotated)
    pattern = r"(?:[a-zA-Z_?])?".join(re.escape(x) for x in FRACTION.split(stem)[::3])
    if not re.fullmatch(pattern, linear(rec)):
        return False
    if not has_stack and not re.search("[一-鿿]", source):
        return math_symbols(annotated) == source and bool(re.search("[²³⁴⁵⁶⁷⁸⁹]", rec))
    return True


def verify_fractions(page, box, parts, models):
    wanted = FRACTION.findall("".join(p.get("expr", "") for p in parts))
    area = (box + (-1.5, -1.5, 1.5, 1.5)) & page.rect
    found = stacks(components(page, area, dark=True), area)
    if len(wanted) != len(found) or len(found) > 4:
        return
    trace = []
    for (top, bottom), rect in zip(wanted, found):
        r = (rect + (-0.85, -0.3, 0.85, 0.3)) & page.rect
        for digits, lo, hi in ((top, 0, 0.46), (bottom, 0.54, 1)):
            clip = fitz.Rect(r.x0, r.y0 + lo * r.height, r.x1, r.y0 + hi * r.height)
            t, q = models.recognize(raster(page, clip, 8))
            if t.strip() != digits or q < 0.95:
                return
            trace.append(dict(box=rounded(clip), digits=digits, score=q))
    return trace


def recover(page, spans, layout, recognizer, models, issues):
    blocked = [
        v["box"]
        for v in layout
        if v["type"] in ("table", "image", "chart", "seal") and v["score"] > 0.46
    ]
    budget = 6
    for s in spans:
        if not budget:
            break
        if (
            s["source"] != "ocr"
            or s.get("vertical")
            or s.get("parts")
            or s.get("expr")
            or s.get("method")
        ):
            continue
        t = s["text"]
        b = fitz.Rect(s["box"])
        if not (
            8 <= len(t) <= 115
            and LABEL.match(linear(t))
            and re.search("[a-zA-Z]", t)
            and re.search("[=+×÷·−-]", t)
            and re.search("[²³⁴⁵⁶⁷⁸⁹㎡÷]|已知|求|其中|若", t)
            and 6 <= b.height <= 36
            and 3 * b.height <= b.width <= 540
        ):
            continue
        if any(overlap(b, v) > 0.08 for v in blocked) or any(
            other is not s and overlap(other["box"], b) > 0.1 for other in spans
        ):
            continue
        budget -= 1
        reads = []
        for pad, z in [(1.5, 4), (3, 5.5)]:
            box = (b + (-pad, -pad, pad, pad)) & page.rect
            result, score = recognizer.read(raster(page, box, z))
            parts = split_line(result) if score >= 0.85 else None
            if not parts:
                break
            reads.append(dict(text=result, confidence=score, parts=parts))
        if len(reads) != 2 or reads[0]["parts"] != reads[1]["parts"]:
            issues.append(
                dict(
                    page=page.number + 1,
                    code="math_uncertain",
                    reason="unirec_disagreement",
                    box=s["box"],
                )
            )
            continue
        parts = reads[0]["parts"]
        rec, q = models.recognize(raster(page, b, 5))
        proof = None
        if q >= 0.84 and agrees_with_line(t, rec, parts):
            proof = verify_fractions(page, b, parts, models)
        if proof is None:
            issues.append(
                dict(
                    page=page.number + 1,
                    code="math_uncertain",
                    reason="unirec_conflict",
                    box=s["box"],
                )
            )
            continue
        s.update(
            initial=[s.copy()],
            method="inline_algebra",
            parts=parts,
            text="".join(p["text"] for p in parts),
            math_evidence=[
                dict(
                    model="unirec", reads=reads, rec6=rec, confidence=q, fractions=proof
                )
            ],
        )
        issues.append(
            dict(
                page=page.number + 1,
                code="verified_math",
                reason="unirec",
                box=s["box"],
            )
        )

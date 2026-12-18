"""Re-read ambiguous, labelled algebra lines. Only corroborated parts enter Word."""

import re
import unicodedata

import pymupdf as fitz

from .math_context import (
    GRID_PX,
    LABEL,
    LINE_PX,
    MARGIN,
    algebra_signal,
    expand,
    ink,
    line_region,
    protected,
    sample,
)
from .math_scan import normalize_latex
from .parse import overlap, rounded
from .quality import math_symbols
from .scan_math_regions import stacks
from .verify_math import linear

MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]")
FRACTION = re.compile(r"\[(\d{1,3})/(\d{1,3})\]")


def source_connectors(raw, parts):
    """Match non-mathematical tokens in order and keep the source glyphs.

    Formula readers may normalize spaces, punctuation or word boundaries. An
    unfamiliar word in the original must not disappear inside a formula.
    """
    normalized = linear(raw)
    candidate = linear("".join(p["text"] for p in parts))

    # Preserve all prose outside the supported ASCII algebra alphabet.
    def words(s):
        return [c for c in s if c.isalpha() and not c.isascii()]

    if words(normalized) != words(candidate):
        return
    # Never fold differently cased variables to the same mathematical symbol.
    letters_raw = re.findall(r"[a-zA-Z]", normalized)
    letters_new = re.findall(r"[a-zA-Z]", candidate)
    if len(letters_raw) == len(letters_new) and any(
        old != new and old.casefold() == new.casefold()
        for old, new in zip(letters_raw, letters_new)
    ):
        return
    original = []
    start = 0
    copied_until = 0
    indices = [
        i for i, c in enumerate(raw) for _ in unicodedata.normalize("NFKC", c).strip()
    ]
    for part in parts:
        if part.get("expr"):
            original.append(part.copy())
            continue
        literal = part["text"].strip()
        if not literal:
            continue
        # Normalization only affects comparison. Copy punctuation, case and
        # whitespace from the source rather than re-emitting the decoder text.
        token = linear(literal)
        if not token:
            return
        pos = normalized.find(token, start)
        if pos < 0:
            return
        end = pos + len(token)
        if end > len(indices):
            return
        a, b = indices[pos], indices[end - 1] + 1
        while a > copied_until and raw[a - 1].isspace():
            a -= 1
        while b < len(raw) and raw[b].isspace():
            b += 1
        original.append(dict(text=raw[a:b]))
        copied_until = b
        start = end
    # A changed Latin word or a code is ambiguous. Protect whole words
    # without confusing adjacent single-letter algebraic variables.
    words_raw = re.findall(r"[a-zA-Z]{3,}", raw)
    words_new = re.findall(r"[a-zA-Z]{3,}", "".join(p["text"] for p in original))
    if words_raw != words_new:
        return
    if not original:
        return
    if raw.strip()[-1:] in (".", "。", ";", "；") and not original[-1][
        "text"
    ].rstrip().endswith(raw.strip()[-1]):
        original.append(dict(text=raw.strip()[-1]))
    return original


def split_line(text):
    """Read only closed math delimiters and short prose. Reject unsupported syntax."""
    parts = []
    end = 0
    for m in MATH.finditer(text):
        prose = text[end : m.start()].strip()
        inner = m[1] if m[1] is not None else m[2]
        if not inner.strip():
            return
        expr = normalize_latex(inner.replace("~", " "), signed_powers=True)
        # A lone variable enclosed by inline delimiters is often a prose
        # reference. Preserve it as a literal, never infer an expression.
        if not expr and re.fullmatch("[A-Za-z]", inner.strip()):
            literal = text[end : m.start()] + inner.strip()
            if not re.fullmatch(
                r"(?:\(\d{1,2}\))?[,，]?[^\W\d_]+(?:[,，][^\W\d_]+)*", linear(literal)
            ):
                return
            parts.append(dict(text=literal.strip()))
            end = m.end()
            continue
        if not expr or expr[-1] in "+-×÷·=,":
            return
        if not re.fullmatch(r"[a-zA-Z0-9+·,=()÷×^{}-]+", FRACTION.sub("1", expr)):
            return
        if prose and linear(prose) == "," and parts and "expr" in parts[-1]:
            expr = parts.pop()["expr"] + "," + expr
        elif prose:
            if not re.fullmatch(
                r"(?:\(\d{1,2}\))?[,，]?[^\W\d_]*(?:[,，][^\W\d_]+)*[：:]?",
                linear(prose),
            ):
                return
            parts.append(dict(text=prose))
        parts.append(dict(text=math_symbols(expr), expr=expr))
        end = m.end()
    if not any(p.get("expr") for p in parts):
        return
    tail = text[end:].strip()
    if tail:
        if not re.fullmatch(r"[^\W\d_]+[。.]?", "".join(tail.split())):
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
    if not source_connectors(raw, parts):
        return False
    if re.findall(r"[=+÷×·-]", source) != re.findall(r"[=+÷×·-]", annotated):
        return False
    # Do not allow a digit to move between two equalities, or a model
    # to change a coefficient that was already present in the source line.
    for left, right in zip(
        source.split("=")[1:], annotated.split("=")[1:], strict=True
    ):
        literal = re.match(r"-?\d+", left)
        if literal and not re.match(re.escape(literal[0]) + r"(?!\d)", right):
            return False
    digits = iter(re.findall(r"\d+", annotated))
    if not all(n in digits for n in re.findall(r"\d+", source)):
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
    if not has_stack and not any(not part.get("expr") for part in parts):
        return math_symbols(annotated) == source and bool(re.search("[²³⁴⁵⁶⁷⁸⁹]", rec))
    return True


def verify_fractions(page, box, parts, models):
    wanted = FRACTION.findall("".join(p.get("expr", "") for p in parts))
    area = expand(box, box.height) & page.rect
    found = stacks(ink(page, area, box.height), area, tolerance=box.height / 96)
    if len(wanted) != len(found) or len(found) > 4:
        return
    trace = []
    for (top, bottom), rect in zip(wanted, found):
        # Allow a narrow stroke of whitespace outside each observed stack.
        dx, dy = rect.width * MARGIN, rect.height * MARGIN / 4
        r = (rect + (-dx, -dy, dx, dy)) & page.rect
        for digits, lo, hi in ((top, 0, 0.46), (bottom, 0.54, 1)):
            clip = fitz.Rect(r.x0, r.y0 + lo * r.height, r.x1, r.y0 + hi * r.height)
            t, q = models.recognize(sample(page, clip, margin=0, pixels=GRID_PX))
            if t.strip() != digits or q < 0.95:
                return
            trace.append(dict(box=rounded(clip), digits=digits, score=q))
    return trace


def recover(page, spans, layout, recognizer, models, issues):
    blocked = protected(layout)
    budget = 6
    for s in spans:
        if not budget:
            break
        if (
            s["source"] != "ocr"
            or s.get("vertical")
            or s.get("parts")
            or s.get("expr")
            or s.get("method") not in (None, "rec6")
        ):
            continue
        t = s["text"]
        b = fitz.Rect(s["box"])
        if not line_region(page, b) or not algebra_signal(t):
            continue
        guard = expand(b, b.height, 2 * MARGIN)
        if any(guard.intersects(fitz.Rect(v)) for v in blocked) or any(
            other is not s and overlap(other["box"], guard) > 0.1 for other in spans
        ):
            continue
        budget -= 1
        reads = []
        for margin, pixels in [(MARGIN, LINE_PX), (2 * MARGIN, GRID_PX)]:
            result, score = recognizer.read(
                sample(page, b, margin=margin, pixels=pixels)
            )
            parts = split_line(result) if score >= 0.85 else None
            if not parts:
                failure = "syntax" if score >= 0.85 else "confidence"
                break
            reads.append(dict(text=result, confidence=score, parts=parts))
        if len(reads) != 2 or reads[0]["parts"] != reads[1]["parts"]:
            issues.append(
                dict(
                    page=page.number + 1,
                    code="math_uncertain",
                    reason="unirec_disagreement",
                    stage=failure if len(reads) < 2 else "views",
                    box=s["box"],
                )
            )
            continue
        parts = reads[0]["parts"]
        rec, q = models.recognize(sample(page, b, margin=0, pixels=GRID_PX))
        proof = None
        stage = "rec_confidence" if q < 0.84 else "independent_line"
        if q >= 0.84 and agrees_with_line(t, rec, parts):
            stage = "fraction_geometry"
            proof = verify_fractions(page, b, parts, models)
        if proof is None:
            issues.append(
                dict(
                    page=page.number + 1,
                    code="math_uncertain",
                    reason="unirec_conflict",
                    stage=stage,
                    box=s["box"],
                )
            )
            continue
        parts = source_connectors(t, parts)
        if not parts:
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

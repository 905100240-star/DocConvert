"""Recover scanned display expressions with local optical math recognition."""

import re
import unicodedata
from collections import Counter
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import inside, overlap, rounded

COMMANDS = {
    "times": "×",
    "div": "÷",
    "cdot": "·",
    "%": "%",
    "colon": ":",
    "left": "",
    "right": "",
    "big": "",
    "Big": "",
    "bigg": "",
    "Bigg": "",
    "lbrack": "[",
    "rbrack": "]",
    "pi": "π",
    "circ": "°",
    "pm": "±",
    "approx": "≈",
    "leq": "≤",
    "geq": "≥",
    "neq": "≠",
    "mathrm": "",
    "mathbf": "",
    "mathit": "",
    "mathtt": "",
    "quad": "",
    "qquad": "",
    "text": "",
    "textsc": "",
    "boldsymbol": "",
    "scriptstyle": "",
    "displaystyle": "",
    ":": "",
    "bf": "",
    "dfrac": r"\frac",
    "cfrac": r"\frac",
    "tfrac": r"\frac",
    ",": "",
    ";": "",
    "!": "",
    " ": "",
    "frac": r"\frac",
}


def _script_text(src):
    """Preserve Unicode script runs before normalizing full-width punctuation."""
    segments = []
    marker = ""
    for c in unicodedata.normalize("NFC", src):
        kind = unicodedata.decomposition(c).split(" ")[0]
        current = {"<super>": "^", "<sub>": "_"}.get(kind, "")
        if marker != current:
            if marker:
                segments.append("}")
            if current:
                if not segments or (
                    not segments[-1].isalnum()
                    and segments[-1] != ")"
                    and not (marker == "_" and current == "^")
                ):
                    return
                segments.append(current + "{")
            marker = current
        if current:
            literal = unicodedata.normalize("NFKC", c).replace("−", "-")
            if not re.fullmatch(r"[a-zA-Z0-9+-]", literal):
                return
            segments.append(literal)
        elif kind in ("<square>", "<fraction>", "<circle>"):
            return
        else:
            segments.append(c)
    if marker:
        segments.append("}")
    return unicodedata.normalize("NFKC", "".join(segments))


def _ordered_groups(text):
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for c in text:
        if c in pairs.values():
            stack.append(c)
        elif c in pairs and (not stack or stack.pop() != pairs[c]):
            return False
    return not stack


def _readable_line(evidence):
    """Only a complete linear OCR expression can veto a different decode.

    Fragments from stacked fractions and malformed OCR need their separate
    image evidence. A recognizable source line has both operands and a
    well-formed baseline operator, optionally followed by an answer sign.
    """
    s = _script_text(evidence)
    if not s:
        return
    s = "".join(s.split()).replace("−", "-")
    if not _ordered_groups(s):
        return
    # Analyze the baseline separately from existing digit and letter scripts.
    base = re.sub(r"[_^]\{[a-zA-Z0-9]+\}", "", s)
    if not re.fullmatch(r"[a-zA-Z0-9π()×÷·+%=<>≤≥≈≠±.,-]+", base):
        return
    if re.search(r"[a-zA-Z]{3}|[.]([.]|$)|[=+×÷·-]{2}", base):
        return
    if not re.search(r"[a-zA-Z0-9π)%][×÷·+=<>≤≥≈≠±-][a-zA-Z0-9π(]", base):
        return
    if not re.search(r"[a-zA-Z0-9π)%]=?$", base):
        return
    return s


def normalize_latex(src, *, signed_powers=False):
    """Allow only a small math grammar. Never evaluate TeX or pass it to an external process."""
    v = _script_text(src)
    if not v:
        return None
    if signed_powers:
        # Only unwrap a single expression. Do not flatten matrices or multiline TeX.
        wrapper = re.fullmatch(
            r"\s*\\begin\s*\{array\}\s*\{\s*[clr]\s*\}\s*\{(.*)\}\s*(?:\\\\)?\s*\\end\s*\{array\}\s*",
            v,
        )
        if wrapper and not re.search(r"&|\\\\", wrapper[1]):
            v = wrapper[1]
        v = re.sub(
            r"\\(?:mathfrak|pmb|mathbf|mathrm)\s*\{\s*([a-zA-Z0-9]+)\s*\}", r" \1 ", v
        )
        v = re.sub(
            r"(?<![\^_])\{\s*(\([^{}]*\^\s*\{\s*\d+\s*\}[^{}]*\))\s*\}(?=\s*\^)",
            r"\1",
            v,
        )
    # Strip *style-only* groups before parsing fractions. Removing just the
    # command leaves nested braces inside a numerator, e.g. \frac{\mathbf{m}+n}{2}.
    if "frac" in v:
        v = re.sub(
            r"\\(?:mathbf|mathrm|mathit|mathsf|mathtt|textsc|boldsymbol|pmb)\s*\{\s*([a-zA-Z0-9π]+)\s*\}",
            r" \1 ",
            v,
        )
    v = re.sub(r"\\([A-Za-z]+|.)", lambda m: COMMANDS.get(m[1], "?"), v)
    v = re.sub(r"\s+", "", v).replace("−", "-")
    # Raised problem numbers preceding a parenthesized expression are labels.
    v = re.sub(r"^\^\{(\(\d{1,2}\))\}(?=\()", r"\1", v)
    v = re.sub(r"\{\{([a-zA-Zπ0-9.]+)\}\}", r"{\1}", v)
    v = re.sub(r"\\frac\{([a-zA-Zπ0-9.+-]+)\}\{([a-zA-Zπ0-9.+-]+)\}", r"[\1/\2]", v)
    v = re.sub(r"\^([0-9])", r"^{\1}", v)
    # Preserve group boundaries: flattening a-(b+c) would change a signed power.
    if signed_powers and re.search(r"\^\{[^{}]*\{[^{}]*[+-][^{}]*\}", v):
        return None
    v = re.sub(r"(?<![_^])\{([^{}]*)\}", r"\1", v)
    v = v.replace("^{°}", "°")
    if (
        not v
        or len(v) > 120
        or not re.fullmatch(r"[0-9a-zA-Z π°:·±≈≤≥≠<>×÷+=%./,()\[\]{}^_-]+", v)
    ):
        return None
    if not re.search(r"\d", v) and not (
        signed_powers and re.search(r"\^\{[a-zA-Z]+[+-][a-zA-Z]+\}", v)
    ):
        return None
    if not re.search(r"[÷×+:=/%^<>≤≥-]", v):
        return None
    if re.search(r"[a-zA-Z]{3}|[=÷×+]{2}|[,{]$|^[-+.]{2}", v):
        return None
    if not _ordered_groups(v):
        return None
    cleaned = re.sub(r"[_^]\{[0-9a-zA-Z]+\}", "", v)
    if signed_powers:
        cleaned = re.sub(
            r"(?<=[0-9a-zA-Z)])\^\{(?:[0-9a-zA-Z]{1,5}(?:[+-][0-9a-zA-Z]{1,5}){1,3}|-\d{1,3})\}",
            "",
            cleaned,
        )
    if re.search(r"[{}_^]", cleaned):
        return None
    if "/" in re.sub(r"\[[^\[\]/]+/[^\[\]/]+\]", "", v):
        return None
    return v


def display_boxes(layout, spans):
    """Deduplicate and join overlapping detector boxes along a single math baseline."""
    rects = []
    for d in layout:
        if (
            d["type"] != "display_formula"
            or d["score"] < 0.55
            or d.get("numbered_slots")
        ):
            continue
        r = fitz.Rect(d["box"])
        if r.height > 50 or r.width < 13 or r.height < 5:
            continue
        if any(
            z["type"] in ("table", "image", "chart") and overlap(r, z["box"]) > 0.45
            for z in layout
        ):
            continue
        if any(
            inside(s, r) and re.search(r"[\u3400-\u9fff]{2}", s["text"]) for s in spans
        ):
            continue
        for a in rects:
            if (
                abs((a.y0 + a.y1) - (r.y0 + r.y1)) < 0.65 * min(a.height, r.height)
                and max(a.x0, r.x0) < min(a.x1, r.x1) + 100
            ):
                a.include_rect(r)
                break
        else:
            rects.append(r)
    # A detected half of an equation row may have a matching group on the same baseline.
    for r in rects:
        for s in spans:
            b = fitz.Rect(s["box"])
            if abs((b.y0 + b.y1) - (r.y0 + r.y1)) > r.height * 0.70:
                continue
            if b.x0 > r.x1 + 110 or b.x1 < r.x0 - 110 or b.width > r.width * 2:
                continue
            if re.search(r"[=÷×+:]", s["text"]) and not re.search(
                r"[\u3400-\u9fff]", s["text"]
            ):
                r.include_rect(b)
        yield r


def split_row(page, rect, em):
    """Separate adjacent problems at wide blank runs, then trim to visible ink."""
    z = 5
    r = (rect + (-2, -1.3, 2, 1.3)) & page.rect
    if r.is_empty:
        return []
    img = raster(page, r, z)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ink = gray < 156
    # Remove fragments of the line above/below, separated from the formula by whitespace.
    active = np.flatnonzero(ink.sum(1) > 1)
    for run in np.split(
        active, np.where(np.diff(active) > max(4, len(gray) * 0.10))[0] + 1
    ):
        if (
            len(run)
            and len(run) < len(gray) * 0.13
            and (run[-1] < len(gray) * 0.15 or run[0] > len(gray) * 0.85)
        ):
            ink[run] = False
    xs = np.flatnonzero(ink.sum(0) >= 2)
    if not len(xs):
        return []
    groups = np.split(
        xs, np.where(np.diff(xs) > max(5.2, em * 0.92, rect.height * 0.29) * z)[0] + 1
    )
    crops = []
    for g in groups:
        if len(g) < z * 2:
            continue
        l, u = int(g[0]), int(g[-1]) + 1
        ys = np.flatnonzero(ink[:, l:u].sum(1) >= 2)
        if len(ys) < z * 2:
            continue
        t, v = int(ys[0]), int(ys[-1]) + 1
        box = rounded(
            (
                (l + int(r.x0 * z)) / z,
                (t + int(r.y0 * z)) / z,
                (u + int(r.x0 * z)) / z,
                (v + int(r.y0 * z)) / z,
            )
        )
        crops.append((box, img[t:v, l:u]))
    return crops


def infer_expr(models, img, evidence, *, edge=False, observed_fractions=0):
    candidates = []
    signatures = Counter()
    height = img.shape[0]
    decimals = re.findall(r"(?<!\d)\d+\.\d+", evidence)

    # OCR concatenation across stacked baselines is not a linear expression.
    # Require every visible fraction stack to survive as a separate node.
    complete = None if observed_fractions else _readable_line(evidence)

    def consistent(v):
        if observed_fractions and v.count("/") != observed_fractions:
            return False
        if complete is not None and v != complete:
            return False
        if (
            evidence.count("%") + evidence.count("％") != v.count("%")
            and evidence.strip()
        ):
            return False
        # Cross-check the variable case where OCR and formula recognition
        # differ only in case. Never silently turn a letter into a percent sign.
        source = "".join(c for c in evidence if c.isalpha())
        output = "".join(c for c in v if c.isalpha())
        if source and source.casefold() == output.casefold() and source != output:
            return False
        # Compare decimal positions only where the same contiguous digits occur.
        return all(d in v or d.replace(".", "") not in v for d in decimals)

    attempts = [0.09, 0.21, 0.035]
    if decimals or "%" in evidence:
        attempts.extend([0.11, 0.175, 0.305])
    if edge:
        attempts.extend([0.17, 0.40])
    for ratio in attempts:
        border = max(2, int(ratio * height))
        rgb = cv2.copyMakeBorder(
            img,
            border,
            border,
            border,
            border,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
        tex, score = models.formula(rgb)
        v = normalize_latex(tex)
        if v and score > 0.82:
            # Preserve the recognized case. A letter or multiplication
            # glyph cannot stand in for a missing percentage sign.
            candidates.append((v, score, tex))
            signatures[v] += 1
            if signatures[v] >= 2 and consistent(v):
                break
    candidates = [c for c in candidates if consistent(c[0])]
    if not candidates:
        return None
    chosen, score, tex = max(candidates, key=lambda t: (signatures[t[0]], t[1]))
    if signatures[chosen] < 2:
        if (
            score < 0.965
            or len({"".join(re.findall(r"\d", v)) for v, _, _ in candidates}) > 1
        ):
            return None
    return dict(expr=chosen, confidence=score, latex=tex, votes=signatures[chosen])


def supplementary_rows(layout, spans, em):
    """Find arithmetic in single-line regions classified as text, outside diagrams."""
    for d in layout:
        if d["type"] != "text" or d["score"] < 0.72:
            continue
        r = fitz.Rect(d["box"])
        if r.width < 6 * em or not 0.65 * em < r.height < em * 3.1:
            continue
        if any(
            z["type"] in ("table", "image", "chart", "display_formula")
            and overlap(r, z["box"]) > 0.25
            for z in layout
        ):
            continue
        parts = [s for s in spans if inside(s, r)]
        evidence = "".join(s["text"] for s in parts)
        if re.search(r"[一-鿿①-⑳▲□△]", evidence) or any(
            s["source"] != "ocr" for s in parts
        ):
            continue
        if len(re.findall(r"(?<=\d)[x×÷+-](?=\d)", evidence)) < 2:
            continue
        yield r


def check_end_sign(models, img, expr):
    """Read a short operation independently to distinguish ≈ from an answer equals."""
    if not re.fullmatch(r"\d+[-+×÷]\d+=", expr):
        return None
    votes = 0
    for pad in (5, 7, 9):
        s, q = models.recognize(
            cv2.copyMakeBorder(
                img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
        )
        if q >= 0.90 and s.replace(" ", "") == expr[:-1] + "≈":
            votes += 1
        elif q >= 0.97 and s.replace(" ", "") == expr:
            return None
        if votes >= 2:
            return expr[:-1] + "≈"


def confirm_plain(models, img, evidence):
    """Two extra crops must agree with the original for a simple linear calculation."""

    def canonical(s):
        v = "".join(unicodedata.normalize("NFKC", s).split()).replace("−", "-")
        return v

    # A keyboard x between two numbers can suggest multiplication, but only
    # corroborate the sign if BOTH image reads contain the actual glyph.
    original = re.sub(r"(?<=\d)[xX](?=\d)", "×", canonical(evidence))
    if not re.fullmatch(
        r"(?:\(\d{1,2}\))?\d+(?:[.,]\d+)?(?:[×÷+-]\d+(?:[.,]\d+)?){1,6}=?", original
    ):
        return
    scores = []
    for pad in (3, 5):
        txt, q = models.recognize(
            cv2.copyMakeBorder(
                img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
        )
        if canonical(txt) != original or q < 0.935:
            return
        scores.append(q)
    return dict(
        expr=original, method="plain_agreement", confidence=min(scores), votes=2
    )


def recover_math(page, layout, spans, models, issues):
    em = median([s["size"] for s in spans if s["size"] > 5] or [9])
    edits = []
    regular = list(display_boxes(layout, spans))
    for r in regular + list(supplementary_rows(layout, spans, em)):
        row = split_row(page, r, em)
        if not row or len(row) > 10:
            continue
        for box, img in row:
            if img.shape[1] < img.shape[0] * 0.8 or (
                img.shape[1] < em * 7 and len(row) > 1
            ):
                continue
            window = fitz.Rect(box) + (-1.6, -1.8, 1.6, 1.8)
            hit = [
                s
                for s in spans
                if inside(s, window) or overlap(s["box"], window) > 0.55
            ]
            if any(
                s.get("expr")
                or s["source"] != "ocr"
                or re.search("[\u3400-\u9fff]", s["text"])
                or overlap(s["box"], window) < 0.48
                for s in hit
            ):
                continue
            text = "".join(s["text"] for s in hit)
            if re.search(r"[▲△○□①②③④⑤⑥]", text):
                continue
            prefix = ""
            for s in hit:
                if s["box"][0] < box[0] - em * 1.35:
                    m = re.match(r"^(\d{1,3}[.．、])", s["text"])
                    if m:
                        prefix = m[1]
            result = infer_expr(
                models, img, text.removeprefix(prefix), edge=box[1] < 0.5
            )
            if (
                models
                and len(hit) == 1
                and hit[0]["confidence"] >= 0.8
                and (
                    not result
                    or re.sub(r"\D", "", prefix + result["expr"])
                    != re.sub(r"\D", "", text)
                )
            ):
                result = confirm_plain(models, img, text.removeprefix(prefix)) or result
            if not result:
                issues.append(
                    dict(page=page.number + 1, code="math_uncertain", box=box)
                )
                continue
            expr = result["expr"]
            approx = check_end_sign(models, img, expr) if models else None
            if approx:
                expr = result["expr"] = approx
                result["secondary"] = "rec6"
            digits = re.sub(r"\D", "", prefix + expr)
            original = re.sub(r"\D", "", text)
            # OCR often joins adjacent numerators (or denominators) on one baseline.
            fractions = re.findall(r"\[(\d+)/(\d+)\]", expr)
            streams = [digits] + ["".join(row) for row in zip(*fractions)]
            conflict = any(
                not any(group in row for row in streams)
                for s in hit
                if s["confidence"] > 0.94
                for group in re.findall(r"\d{2,}", s["text"])
            )
            complete = _readable_line(text.removeprefix(prefix))
            if (
                (
                    complete is not None
                    and complete != expr
                    and result.get("method") != "plain_agreement"
                )
                or conflict
                or (
                    len(hit) == 1
                    and hit[0]["confidence"] > 0.94
                    and len(original) > 1
                    and original != digits
                )
            ):
                issues.append(dict(page=page.number + 1, code="math_conflict", box=box))
                continue
            if not hit and result["votes"] < 2:
                continue
            if prefix:
                spans.append(
                    dict(
                        id=f"{page.number + 1}:qno.{len(edits)}",
                        text=prefix,
                        source="ocr",
                        box=[min(s["box"][0] for s in hit), box[1], box[0] - 1, box[3]],
                        y=(r.y0 + r.y1) / 2 + em * 0.3,
                        vertical=False,
                        size=em,
                        confidence=hit[0]["confidence"],
                    )
                )
            edits.append(
                dict(
                    id=f"{page.number + 1}:mfr.{len(edits)}",
                    box=box,
                    size=round(em, 2),
                    y=round((r.y0 + r.y1) / 2 + em * 0.30, 2),
                    source="ocr",
                    vertical=False,
                    text=re.sub(
                        r"\[([^\[\]/]+)/([^\[\]/]+)\]",
                        r"\1\2",
                        re.sub(r"[_^]\{([^{}]+)\}", r"\1", expr),
                    ),
                    initial=hit,
                    **result,
                )
            )
            for s in hit:
                spans.remove(s)
            spans.append(edits[-1])
    if edits:
        issues.append(
            dict(page=page.number + 1, code="math_review", ids=[e["id"] for e in edits])
        )
    return edits

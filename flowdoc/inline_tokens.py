"""Corroborate small, detector-backed tokens inside single OCR lines.

The layout proposal is never a text replacement. Bind a local reading to
the original line with CTC positions and its neighbours, then check the ink
of every script. Only complete tokens are eligible, never arbitrary substrings.
"""

import itertools
import re
import unicodedata as ud
from collections import Counter, defaultdict

import cv2
import pymupdf as fitz

from .inference import raster
from .parse import overlap, rounded
from .quality import math_symbols

_SCRIPT = re.compile(r"([_^])\{([a-zA-Z0-9]+|[+-]\d+)\}")
_UNITS = str.maketrans({"℃": "°C", "℉": "°F"})
_BLOCKED = {"table", "image", "chart", "seal", "display_formula"}
# CPU budget per page: at most 1,536 decoding steps per math engine
# (32 crops, 48 tokens each). This is not a detection threshold.
MAX_TOKEN_CROPS = 32


def _notation(raw, *, allow_edge=False):
    """Strict linear subset shared by the two local math decoders."""
    if not raw or "\n" in raw or r"\\" in raw:
        return
    text = raw.translate(_UNITS)
    for left, right in ((r"\[", r"\]"), (r"\(", r"\)")):
        if text.count(left) != text.count(right):
            return
        text = text.replace(left, "").replace(right, "")
    text = re.sub(
        r"\\(?:mathrm|mathbf|mathit|text|operatorname)\s*\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        text,
    )
    text = re.sub(r"\\times\b", "×", text)
    text = re.sub(r"\\circ\b", "°", text)
    text = re.sub(r"\\[!,; ]|\s", "", text).replace("−", "-")
    text = text.replace("^{°}", "°").replace("^°", "°")
    text = re.sub(r"\{([=×])\}", r"\1", text)
    if not allow_edge and text.startswith("(") != text.endswith(")"):
        return
    text = text.removeprefix("(").removesuffix(")")
    # No nesting, stacking, partial expressions, markup or inferred scope.
    base = _SCRIPT.sub("", text)
    if not re.fullmatch(r"[a-zA-Z0-9]+(?:[.×=+-][a-zA-Z0-9]+)*(?:°[CF]?)?", base):
        return
    if any(
        m.start() == 0 or not text[m.start() - 1].isalnum()
        for m in _SCRIPT.finditer(text)
    ):
        return
    if "°" in text and not re.fullmatch(r"\d+(?:\.\d+)?°[CF]?", text):
        return
    return text


def _positions(expr):
    """Return script ranges in the linear transcription, without TeX offsets."""
    offset = 0
    for m in _SCRIPT.finditer(expr):
        start = m.start() - offset
        yield start, start + len(m[2]), m[1]
        offset += len(m[0]) - len(m[2])


def _readings(text, peaks, target):
    """Project an OCR string onto the flat target, retaining explicit scripts."""
    plain, xs = [], []
    marked = {}
    pending = ""
    for c, x in zip(text, peaks, strict=True):
        if c in "^_":
            if pending:
                return
            pending = c
            continue
        kind = ud.decomposition(c).partition(" ")[0]
        mark = {"<sub>": "_", "<super>": "^"}.get(kind, pending)
        if mark or kind == "<wide>":
            c = ud.normalize("NFKC", c)
        if mark:
            marked[len(plain)] = mark
        pending = ""
        for ch in c.translate(_UNITS).replace("−", "-"):
            plain.append(ch)
            xs.append(x)
    if pending:
        return
    wanted = {k: sign for a, b, sign in _positions(target) for k in range(a, b)}
    flat = math_symbols(target)
    line = "".join(plain)
    for m in re.finditer(re.escape(flat), line):
        i, j = m.span()
        if all(wanted.get(k - i) == v for k, v in marked.items() if i <= k < j):
            yield line[:i], line[j:], xs[i:j]


def _source_range(text, expr, before, after):
    """Existing signs, decimals, units, script glyphs and digits are immutable.

    One previously missing *subscript digit on a letter* may be supported
    independently. Never infer the value of an omitted exponent or a sign.
    """
    flat = math_symbols(expr)
    variants = {flat}
    for i, j, kind in _positions(expr):
        if kind == "_" and j == i + 1 and flat[i].isdigit() and flat[i - 1].isalpha():
            variants.add(flat[:i] + flat[j:])
    if "°" in flat:
        variants = {flat.replace("°", "")}
    matches = []
    for variant in variants:
        for m in re.finditer(re.escape(variant), text):
            i, j = m.span()
            left = ud.normalize("NFKC", text[max(0, i - 1) : i])
            right = ud.normalize("NFKC", text[j : j + 1])
            if left != before[-1:] or right != after[:1]:
                continue
            # Never cut through an identifier, existing script, or larger value.
            if any(
                c and (c.isdecimal() or c.lower() != c.upper() or c in "_^°%")
                for c in (left, right)
            ):
                continue
            if (
                i >= 2
                and left in ".,٫٬:"
                and text[i - 2].isdecimal()
                and variant[0].isdecimal()
                or j + 1 < len(text)
                and right in ".,٫٬:"
                and text[j + 1].isdecimal()
                and variant[-1].isdecimal()
            ):
                continue
            if any(
                c and ud.decomposition(c).startswith(("<super>", "<sub>"))
                for c in (text[i - 1 : i], text[j : j + 1])
            ):
                continue
            matches.append((i, j))
    if len(matches) == 1:
        # The same letter may label different quantities on the same line.
        # A local rewrite may never cross another occurrence of that base.
        i, j = matches[0]
        if text[:i].count(flat[0]) == before.count(flat[0]) and text[j:].count(
            flat[0]
        ) == after.count(flat[0]):
            return i, j


def _geometry(img, expr, peaks, edges=()):
    """Verify relative height and displacement independently of model confidence."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = mask.shape
    if not mask.any() or mask.mean() > 0.5:
        return False
    points = [x * w for x in peaks]
    if "°" in expr:
        # A small raised loop must lie immediately after the last numeral.
        # A slash, baseline zero or disconnected fleck is insufficient.
        i = expr.index("°")
        loops, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is None:
            return False
        rings = []
        for contour, link in zip(loops, tree[0]):
            x, y, a, b = cv2.boundingRect(contour)
            if (
                link[2] >= 0
                and points[i - 1] < x + a / 2 < points[i] + h / 8
                and h / 7 < b < h / 2
                and min(a, b) >= max(a, b) * 0.7
                and y + b / 2 < h * 0.45
                # A percent sign or baseline numeral has further ink
                # directly beneath the upper loop.
                and mask[y + b :, x : x + a].sum() < (h / 16) ** 2
            ):
                rings.append(x)
        return len(rings) == 1
    # Assign intact ink components by their horizontal centres. A digit can
    # consist of multiple disconnected strokes in a degraded scan.
    # Include surrounding punctuation when assigning strokes, then ignore
    # its groups. Parentheses can be taller than the actual baseline.
    centers = points + [x * w for x in edges]
    groups = [[] for _ in centers]
    for x, y, a, b, mass in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if mass < (h / 16) ** 2:
            continue
        k = min(range(len(centers)), key=lambda i: abs(centers[i] - (x + a / 2)))
        groups[k].append(fitz.Rect(int(x), int(y), int(x + a), int(y + b)))

    def extent(items):
        r = fitz.Rect()
        for group in items:
            for box in group:
                r |= box
        return r

    for i, j, sign in _positions(expr):
        if not all(groups[i:j]):
            # A decoder can hallucinate an extra digit on a real script.
            return False
        base = extent(groups[i - 1 : i])
        script = extent(groups[i:j])
        em = base.height
        if not (
            em >= h / 2
            and em / 3 < script.height < em * 0.85
            and -em / 6 < script.x0 - base.x1 < em / 2
        ):
            return False
        dy = (script.y0 + script.y1 - base.y0 - base.y1) / 2
        if not em / 6 < (dy if sign == "_" else -dy) < em * 0.8:
            return False
    return True


def _proposal(img, span, box, models, extra, line, calls, proof):
    calls["mfr"] += 1
    raw, score = models.formula(img, limit=48)
    proof["mfr"] = [raw, score]
    expr = _notation(raw, allow_edge=True)
    if not expr or not (_SCRIPT.search(expr) or "°" in expr):
        return "unsupported"
    if score < 0.90:
        return "weak_math"
    calls["rec6"] += 1
    crop, cq, peaks = models.recognize_positions(img)
    proof["rec6"] = [crop, cq]
    reads = [
        (xs, peaks[: len(pre)] + peaks[len(peaks) - len(post) :])
        for pre, post, xs in _readings(crop, peaks, expr)
        if pre in ("", "(") and post in ("", ")")
    ]
    if cq < 0.86 or len(reads) != 1:
        return "crop_disagreement"
    if not _geometry(img, expr, *reads[0]):
        return "ink_disagreement"
    if extra is not None:
        calls["unirec"] += 1
        out, q = extra.read(img, limit=48)
        proof["unirec"] = [out, q]
        if q < 0.75 or _notation(out, allow_edge=True) != expr:
            return "decoder_disagreement"
    row, rq, locations = line()
    proof["line_score"] = rq
    a = fitz.Rect(span["box"])
    xs = [a.x0 + a.width * t for t in locations]
    # CTC peaks can lag the stroke centre by a fraction of a character.
    # Both ends must be inside this region and bracket its middle.
    center = (box.x0 + box.x1) / 2
    margin = box.height / 6
    anchors = [
        (left, right)
        for left, right, ps in _readings(row, xs, expr)
        if box.x0 - margin <= min(ps) <= center + margin
        and center - margin <= max(ps) <= box.x1 + margin
    ]
    if rq < 0.90 or len(anchors) != 1:
        if not anchors and rq >= 0.90:
            proof["line_token"] = "".join(
                c for c, x in zip(row, xs, strict=True) if box.x0 <= x <= box.x1
            ).strip()
        return "line_disagreement"
    pair = _source_range(span["text"], expr, *anchors[0])
    if pair is None:
        return "source_conflict"
    i, j = pair
    # Never silently drop a decoder's unmatched parenthesis. Only a
    # matching neighbour in the source can explain a one-sided crop.
    for reader in ("mfr", "unirec"):
        if reader not in proof:
            continue
        value = proof[reader][0]
        if _notation(value) is None:
            left = ud.normalize("NFKC", span["text"][max(0, i - 1) : i])
            right = ud.normalize("NFKC", span["text"][j : j + 1])
            if ("(" in value and left != "(") or (")" in value and right != ")"):
                return "unpaired_delimiter"
    raw = span["text"][i:j]
    flat = math_symbols(expr)
    if raw != flat and extra is None:
        return "missing_witness"
    # The earlier prose pass may have observed a different digit on this
    # line. A later resampling by the same recognizer cannot overrule it.
    prior = span.get("rejected_reading", {}).get("text")
    if raw != flat and prior:
        consistent = any(
            _source_range(span["text"], expr, before, after) == pair
            for before, after, _ in _readings(prior, range(len(prior)), expr)
        )
        if not consistent:
            return "prior_conflict"
    return {
        "range": [i, j],
        "original": raw,
        "text": flat,
        "expr": expr,
        "peaks": [round(t, 4) for t in reads[0][0]],
        "readings": proof,
        "box": rounded(box),
    }


def _apply(span, accepted):
    parts = []
    text = span["text"]
    start = 0
    for item in accepted:
        i, j = item["range"]
        if start < i:
            parts.append({"text": text[start:i]})
        part = {"text": item["text"]}
        if _SCRIPT.search(item["expr"]):
            part["expr"] = item["expr"]
        parts.append(part)
        start = j
    if start < len(text):
        parts.append({"text": text[start:]})
    span.update(
        initial=[span.copy()],
        method="inline_tokens",
        inline_tokens=accepted,
        math_evidence=[
            {"model": "mfr", "expr": item["expr"], "box": item["box"]}
            for item in accepted
            if _SCRIPT.search(item["expr"])
        ],
        text="".join(t["text"] for t in parts),
        parts=parts,
    )


def _advise(page, review, spans, blocked, boxes, advisor, calls):
    """Collect one optional opinion after all edits. Never pass it back to arbitration."""
    from .math_context import expand

    for item in review:
        # These two decisions occur only after MFR, local OCR and ink agree.
        # Require a readable opposing vote. A low score alone is insufficient.
        if item["reason"] not in {"decoder_disagreement", "line_disagreement"}:
            continue
        proof = item["readings"]
        expr = _notation(proof["mfr"][0])
        if item["reason"] == "decoder_disagreement":
            other = _notation(proof["unirec"][0])
            if not other or other == expr:
                continue
        else:
            other = _notation(proof.get("line_token", ""))
            if not other or math_symbols(other) == math_symbols(expr):
                continue
        # The VL reader adds a small context margin. Check it independently
        # against regions excluded from the unpadded token path.
        box = fitz.Rect(item["box"])
        guard = expand(box, box.height)
        if (
            any(overlap(guard, b) for b in blocked)
            or any(s["id"] != item["id"] and overlap(guard, s["box"]) for s in spans)
            or any(rounded(b) != item["box"] and overlap(guard, b) for b in boxes)
        ):
            continue
        result = advisor.inline_opinion(page, box)
        if result is None:
            return
        calls["paddle_vl"] = 1
        text, record = result
        if text and _notation(text) == expr:
            record.update(reason="vl_advisory_support", suggestion=expr)
            item["suggestion"] = expr
        item["paddle_vl"] = {"reason": record["reason"], "text": text}
        return


def recover_inline_tokens(
    page, layout, spans, models, issues, extra=None, *, advisor=None
):
    """Keep ownership unchanged. Emit an audit trail even for formatting-only edits."""
    boxes = [
        fitz.Rect(r["box"]) & page.rect
        for r in sorted(layout, key=lambda r: r.get("score", 0), reverse=True)
        if r["type"] == "inline_formula" and r["score"] >= 0.6
    ]
    blocked = [r["box"] for r in layout if r["type"] in _BLOCKED]
    rejected = Counter()
    calls = {"mfr": 0, "rec6": 0, "unirec": 0}
    review = []
    ready = defaultdict(list)
    cache = {}
    for b in boxes:
        if calls["mfr"] >= MAX_TOKEN_CROPS:
            rejected["budget"] += 1
            continue
        if b.is_empty or b.width > 10 * b.height or any(overlap(b, r) for r in blocked):
            rejected["blocked"] += 1
            continue
        owners = [s for s in spans if overlap(b, s["box"])]
        if len(owners) != 1 or any(r is not b and overlap(b, r) for r in boxes):
            rejected["overlap"] += 1
            continue
        s = owners[0]
        a = fitz.Rect(s["box"])
        # PP-OCRv6 resizes a line to 48 px and limits it to 2400 px.
        # Avoid more than twofold horizontal compression in the CTC pass.
        if (
            s["source"] != "ocr"
            or any(
                s.get(key)
                for key in (
                    "parts",
                    "expr",
                    "blank_rules",
                    "vertical",
                    "latex",
                    "math_evidence",
                    "hidden",
                    "system",
                )
            )
            or not 0.5 * a.height <= b.height <= 1.5 * a.height
            or a.width > 2 * (2400 / 48) * a.height
            or overlap(b, a) < 0.75
            or not any(c.isascii() and c.isalnum() for c in s["text"])
        ):
            rejected["ineligible"] += 1
            continue

        def line(sid=s["id"], rect=a):
            if sid not in cache:
                calls["rec6"] += 1
                cache[sid] = models.recognize_positions(
                    raster(page, rect, 48 / rect.height)
                )
            return cache[sid]

        proof = {}
        img = raster(page, b, 72 / b.height)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if not mask.any() or mask.mean() > 0.5:
            rejected["no_clear_ink"] += 1
            continue
        result = _proposal(img, s, b, models, extra, line, calls, proof)
        if isinstance(result, str):
            rejected[result] += 1
            if result not in {"unsupported", "weak_math"}:
                review.append(
                    {
                        "id": s["id"],
                        "box": rounded(b),
                        "reason": result,
                        "readings": proof,
                    }
                )
        else:
            ready[s["id"]].append(result)
    if rejected["budget"]:
        issues.append(
            dict(
                code="coverage_limit",
                page=page.number + 1,
                stage="inline_tokens",
                skipped=rejected["budget"],
            )
        )
    accepted = 0
    for span in spans:
        batch = sorted(ready.get(span["id"], ()), key=lambda p: p["range"])
        if not batch:
            continue
        if any(a["range"][1] > b["range"][0] for a, b in itertools.pairwise(batch)):
            rejected["ambiguous_range"] += len(batch)
            review.extend(
                {"id": span["id"], "box": p["box"], "reason": "ambiguous_range"}
                for p in batch
            )
            continue
        _apply(span, batch)
        accepted += len(batch)
    if advisor is not None and extra is not None and review:
        _advise(page, review, spans, blocked, boxes, advisor, calls)
    return {
        "candidates": len(boxes),
        "accepted": accepted,
        "rejected": dict(rejected),
        "calls": calls,
        "review": review,
    }

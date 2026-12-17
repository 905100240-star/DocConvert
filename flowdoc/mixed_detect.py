"""Find mathematical runs inside Chinese prose using OCR locations and ink."""

import re
import unicodedata
from collections import Counter

import pymupdf as fitz

from .inference import raster
from .math_context import line_region
from .parse import overlap, rounded, union
from .quality import math_symbols
from .scan_math_regions import components, extent, stacks
from .verify_math import contrast_read, linear

DELIMS = re.compile(r"^[（(]\d{1,2}[）)]|[,，]?[一-鿿]+[:：]?|[。.;；]$")
NUMBERED = re.compile(r"^[（(]\d{1,2}[）)]")


def chunks(t):
    start = 0
    for mark in DELIMS.finditer(t):
        if mark.start() > start:
            yield start, mark.start(), True
        yield mark.start(), mark.end(), False
        start = mark.end()
    if start < len(t):
        yield start, len(t), True


def region(group, peaks, start, end, r):
    """Cut between neighbouring ink components, not at the CTC peak itself."""
    left = (peaks[start - 1] + peaks[start]) * 0.5 if start else r.x0
    right = (peaks[end - 1] + peaks[end]) * 0.5 if end < len(peaks) else r.x1 + 1
    cut = [v for v in group if left < (v.x0 + v.x1) / 2 < right]
    if len(cut) < 2:
        return
    box = extent(cut)
    if box.width >= r.height * 0.5 and 0.25 * r.height < box.height <= 1.5 * r.height:
        return box, cut


def corroborate(val, raw, alt, has_stack):
    plain = math_symbols(val)
    a, b = linear(raw), linear(alt)
    if not re.search("[a-zA-Z]", val) or not re.fullmatch(
        r"[a-zA-Z0-9·()÷×.,=\[\]/^{}+-]+", val
    ):
        return False
    if "/" in val:
        # The formula must be a simple given with an actual fraction bar.
        m = re.fullmatch(r"([a-zA-Z]{1,3}=)\[(\d{1,3})/(\d{1,3})\]", val)
        return bool(
            m and has_stack and all(t in (m[1], m[1] + m[2], plain) for t in (a, b))
        )
    if "^{" not in val:
        return False
    if plain == b or plain == a:
        return True
    if "·" in plain and "." in b and not re.search(r"\d\.\d", b):
        return plain == b.replace(".", "·")
    # Common OCR damage: a raised digit is both encoded as Unicode and
    # repeated as a baseline digit. Remove only an identical adjacent copy.
    collapsed = re.sub(
        r"([²³⁴⁵⁶⁷⁸⁹])([2-9])", lambda m: m[1] if linear(m[1]) == m[2] else m[0], alt
    )
    if plain == linear(collapsed):
        return True
    return False


def decode(page, models, rect, ink, raw, alt):
    readings = contrast_read(page, rect, models, signed_powers=True)
    votes = Counter(t["expr"] for t in readings if t["score"] >= 0.91)
    # Do not transfer a vote across different operators. An independently
    # decoded structure and both complete OCR strings may support a singleton.
    for val, count in votes.most_common():
        if count < 2:
            if (
                len(votes) != 1
                or math_symbols(val) != linear(raw)
                or linear(raw) != linear(alt)
                or max(t["score"] for t in readings if t["expr"] == val) < 0.96
            ):
                continue
        if not corroborate(val, raw, alt, bool(stacks(ink, rect))):
            continue
        # Reject unrelated changes even if the layout decoder repeats them.
        if "/" not in val:
            old, new = linear(raw), math_symbols(val)
            if re.findall("[=+÷×-]", old) != re.findall("[=+÷×-]", new):
                continue
            old_base = linear(re.sub('[²³⁴⁵⁶⁷⁸⁹ªº°ⁿ*＊"“”]', "", raw))
            if any(n not in new for n in re.findall(r"\d+", old_base)) and old != new:
                continue
        return val, dict(box=rounded(rect), ctc=alt, reads=readings)
    return None


def recover_mixed(page, spans, layout, models, issues, regions):
    budget = 12
    for s in list(spans):
        if budget <= 0:
            break
        if s not in spans or s["source"] != "ocr" or s.get("vertical") or s.get("expr"):
            continue
        if s.get("parts") and s.get("method") != "inline_algebra":
            continue
        t = "".join(s["text"].split())
        if (
            not NUMBERED.match(t)
            or not re.search("[一-鿿]", t)
            or "=" not in t
            or not re.search("[a-z°]", t)
        ):
            continue
        if any(unicodedata.decomposition(c).startswith("<square>") for c in t):
            continue
        if s.get("parts") and not re.search(r'[*＊°"]', t):
            continue
        if not re.search(r"[²³⁴⁵⁶⁷⁸⁹*＊°]|\d[a-z][+-]|=$", t):
            continue
        source = fitz.Rect(s["box"])
        if not line_region(page, source) or len(t) > 85:
            continue
        hits = [
            b
            for b in regions
            if overlap(source, b) > 0.62 and overlap(b, source) > 0.62
        ]
        if len(hits) != 1:
            continue
        b = hits[0]
        if any(
            d["type"] in ("image", "chart", "table")
            and d["score"] > 0.5
            and overlap(b, d["box"]) > 0.25
            for d in layout
        ):
            continue
        line, q, positions = models.recognize_positions(raster(page, b, 4))
        alt = "".join(line.split())
        peaks = [b.x0 + p * b.width for c, p in zip(line, positions) if c.strip()]
        if q < 0.86 or not NUMBERED.match(alt) or len(alt) != len(peaks):
            continue
        aa = list(chunks(t))
        bb = list(chunks(alt))
        if [v[2] for v in aa] != [v[2] for v in bb]:
            continue
        if any(
            linear(t[x:y]) != linear(alt[u:v])
            for (x, y, expr), (u, v, _) in zip(aa, bb)
            if not expr
        ):
            continue
        # A detached denominator can be the only surviving box of a stack.
        right = [
            fitz.Rect(d["box"])
            for d in layout
            if d["type"] == "inline_formula"
            and d["score"] > 0.83
            and b.x0 < d["box"][0] < b.x1
            and abs(d["box"][2] - b.x1) < b.height
            and overlap(d["box"], b) > 0.34
            and fitz.Rect(d["box"]).height < 2 * b.height
        ]
        full = (b | right[0]) if len(right) == 1 else b
        group = components(page, full + (-0.4, -1.7, 0.5, 1.7), dark=True)
        stop = None
        if t.endswith("=") and right and group:
            dot = max(group, key=lambda v: v.x1)
            if (
                max(dot.width, dot.height) < 0.2 * b.height
                and dot.y0 > b.y0 + 0.5 * b.height
                and dot.x0
                > max((v.x1 for v in group if v != dot), default=dot.x1) + 0.25
            ):
                stop = dot
                group.remove(dot)
        parts = []
        observations = []
        for (x, y, expr), (u, v, _) in zip(aa, bb):
            raw = t[x:y]
            if not expr:
                parts.append(dict(text=raw))
                continue
            if len(raw) < 3 and not raw.endswith("="):
                if (
                    len(raw) == 2
                    and raw == alt[u:v]
                    and raw.isalpha()
                    and observations
                    and all(c in observations[0]["expr"] for c in raw)
                ):
                    parts.append(dict(text=raw, expr=raw))
                else:
                    parts.append(dict(text=raw))
                continue
            found = region(group, peaks, u, v, full)
            if not found or not budget:
                break
            if s.get("parts") and raw in [
                v["text"] for v in s["parts"] if v.get("expr")
            ]:
                parts.append(
                    next(
                        v.copy()
                        for v in s["parts"]
                        if v.get("expr") and raw == v["text"]
                    )
                )
                continue
            budget -= 1
            result = decode(page, models, *found, raw, alt[u:v])
            if not result:
                break
            val, trace = result
            observations.append(dict(expr=val, **trace))
            if x == aa[0][1] and len(parts) == 1:
                val = linear(parts.pop()["text"]) + val
            parts.append(dict(text=math_symbols(val), expr=val))
        else:
            if not observations:
                continue
            stack = next((v for v in observations if "/" in v["expr"]), None)
            extras = [v for v in spans if v is not s and overlap(v["box"], full) > 0.25]
            if extras and (
                not stack
                or not all(
                    v["source"] == "ocr"
                    and not v.get("parts")
                    and not v.get("expr")
                    and re.fullmatch(r"\d{1,3}", v["text"])
                    and stack["expr"].endswith("/" + v["text"] + "]")
                    and overlap(v["box"], stack["box"]) > 0.35
                    for v in extras
                )
            ):
                continue
            original = [s.copy()] + extras
            if stack and stop is not None:
                parts.append(dict(text="."))
            s.update(
                method="inline_algebra",
                parts=parts,
                text="".join(v["text"] for v in parts),
                box=union(original + [dict(box=rounded(full))]),
                initial=original,
                math_evidence=observations,
            )
            for other in extras:
                spans.remove(other)
            issues.append(
                dict(
                    page=page.number + 1,
                    code="verified_math",
                    box=s["box"],
                    reason="ctc_segments",
                )
            )

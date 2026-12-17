"""Verify labelled algebra regions against detected lines and local formula crops."""

import re
from collections import Counter

from .inference import raster
from .math_context import divided, line_region, protected
from .mixed_detect import chunks, region
from .parse import overlap, rounded, union
from .quality import math_symbols
from .scan_math_regions import components
from .verify_math import contrast_read, linear

LABEL = re.compile(r"^\(\d{1,2}\)")


def power_clauses(text):
    """Locate givens and a target by mathematical grammar, not a prompt."""
    if not LABEL.match(linear(text)):
        return
    clauses = [linear(text[i:j]) for i, j, is_expr in chunks(text) if is_expr]
    if len(clauses) != 2 or clauses[0].count("=") < 2 or "=" in clauses[1]:
        return
    return clauses


def candidate(page, models, area):
    reads = contrast_read(page, area, models, signed_powers=True)
    votes = Counter(r["expr"] for r in reads if r["score"] >= 0.92)
    if not votes or votes.most_common(1)[0][1] < 2:
        return
    return votes.most_common(1)[0][0], dict(box=rounded(area), reads=reads)


def agreed_powers(given, goal, raw, alt):
    """Cross-check named exponents against the complete target and all values."""
    terms = given.split(",")
    if not 2 <= len(terms) <= 4:
        return False
    pairs = [re.fullmatch(r"([a-z])\^\{([a-z])\}=(-?\d+)", s) for s in terms]
    target = re.fullmatch(r"([a-z])\^\{([a-z0-9+-]+)\}", goal)
    if not all(pairs) or not target:
        return False
    if any(m[1] != target[1] for m in pairs):
        return False
    names = [m[2] for m in pairs]
    if len(set(names)) != len(names) or sorted(names) != sorted(
        re.findall("[a-z]", target[2])
    ):
        return False
    confirmed = set()
    for text in (raw, alt):
        line = power_clauses(text)
        if not line or line[1] != math_symbols(goal):
            return False
        facts = line[0].split(",")
        if len(facts) != len(pairs):
            return False
        for index, (v, m) in enumerate(zip(facts, pairs)):
            if v == m[1] + m[2] + "=" + m[3]:
                confirmed.add(index)
            # An explicitly read exponent must agree. Missing glyphs still
            # need the independent formula crop and complete target clause.
            if not re.fullmatch(
                m[1] + "(?:" + re.escape(m[2]) + r"|[*°])?=" + re.escape(m[3]), v
            ):
                return False
    # Given the complete, distinct symbol set, only the final missing
    # binding is uniquely determined. Two unknowns admit permutations.
    return len(pairs) - len(confirmed) <= 1


def decode_powers(page, models, hit, alt, locate):
    if len(hit) != 1:
        return
    raw = hit[0]["text"]
    if not power_clauses(raw) or not power_clauses(alt):
        return
    spans = list(chunks(alt))
    source = list(chunks("".join(raw.split())))
    if [s[2] for s in source] != [s[2] for s in spans]:
        return
    parts = []
    evidence = []
    plain = "".join(raw.split())
    for (x, y, is_math), (l, u, _) in zip(spans, source):
        if not is_math:
            if linear(alt[x:y]) != linear(plain[l:u]):
                return
            parts.append(dict(text=plain[l:u]))
            continue
        found = locate(x, y)
        if not found:
            return
        result = candidate(page, models, found[0])
        if not result:
            return
        val, proof = result
        parts.append(dict(text=math_symbols(val), expr=val))
        evidence.append(dict(proof, expr=val))
    if len(evidence) == 2 and agreed_powers(
        evidence[0]["expr"], evidence[1]["expr"], raw, alt
    ):
        return dict(
            method="inline_algebra",
            text="".join(r["text"] for r in parts),
            parts=parts,
            math_evidence=evidence,
        )


def decode_algebra(page, models, hit, alt, locate):
    raw = linear("".join(s["text"] for s in hit))
    label = LABEL.match(linear(alt))
    if not label or not raw.startswith(label[0]):
        return
    if alt.endswith((".", "。", ";", "；")) or any(
        s.get("expr") or s.get("parts") for s in hit
    ):
        return
    found = locate(len(label[0]), len(alt))
    if not found:
        return
    result = candidate(page, models, found[0])
    if not result:
        return
    body, trace = result
    if not re.fullmatch(r"[a-z0-9·()÷×\[\]^{}+-]{5,92}", body) or "^{" not in body:
        return
    expr = label[0] + body
    val = math_symbols(expr)
    # A multiplication dot between parentheses can be read as a full stop.
    if linear(alt).replace(".(", "·(") != val:
        return
    if raw.replace(".(", "·(") != val:
        # Operators need stroke evidence. Bracket shape and count do
        # not imply a particular operation.
        if (
            val.count("÷") != 1
            or raw != val.replace("÷", "+")
            or len(divided(page, found[0])) != 1
        ):
            return
    if raw != val:
        local, q = models.recognize(raster(page, found[0], 4))
        if q < 0.88 or linear(local).replace(".(", "·(") != math_symbols(body):
            return
        trace["crop_ocr"] = [local, q]
    return dict(
        method="verified_math",
        expr=expr,
        text=val,
        math_evidence=[dict(trace, expr=expr)],
    )


def algebra_regions(page, spans, layout, models, issues, regions):
    blocked = protected(layout)
    # Preselect lines from the original evidence to bound recognition cost.
    eligible = []
    for s in spans:
        if (
            s["source"] != "ocr"
            or s.get("expr")
            or s.get("vertical")
            or s.get("math_evidence")
        ):
            continue
        raw = linear(s["text"])
        if ("[" in raw and "]" in raw and re.search("[a-z]", raw)) or (
            LABEL.match(raw)
            and (power_clauses(raw) or re.search(r"\)[A-Za-z][+-][A-Za-z]", raw))
        ):
            eligible.append(s)
    if not eligible:
        return
    budget = 8
    for box in regions:
        if not budget:
            break
        if not line_region(page, box):
            continue
        if not any(v in spans and overlap(v["box"], box) > 0.65 for v in eligible):
            continue
        if any(overlap(box, p) > 0.08 for p in blocked):
            continue
        hit = sorted(
            [s for s in spans if overlap(s["box"], box) > 0.18],
            key=lambda s: s["box"][0],
        )
        if not 1 <= len(hit) <= 3 or any(
            s["source"] != "ocr" or s.get("expr") or overlap(s["box"], box) < 0.60
            for s in hit
        ):
            continue
        raw = linear("".join(s["text"] for s in hit))
        if not LABEL.match(raw):
            continue
        budget -= 1
        line, q, pos = models.recognize_positions(raster(page, box, 4))
        alt = "".join(line.split())
        if q < 0.85 or not LABEL.match(linear(alt)):
            continue
        peaks = [box.x0 + x * box.width for c, x in zip(line, pos) if c.strip()]
        if len(peaks) != len(alt):
            continue
        group = components(
            page,
            box + (-box.height / 24, -box.height / 6, box.height / 24, box.height / 6),
            dark=True,
        )

        def locate(start, end):
            return region(group, peaks, start, end, box)

        recover = decode_powers if "=" in raw else decode_algebra
        result = recover(page, models, hit, alt, locate)
        if not result:
            continue
        before = [s.copy() for s in hit]
        hit[0].update(**result, initial=before, box=union(before), line_check=[alt, q])
        for other in hit[1:]:
            spans.remove(other)
        issues.append(
            dict(
                page=page.number + 1,
                code="verified_math",
                reason="algebra_region",
                box=rounded(box),
            )
        )

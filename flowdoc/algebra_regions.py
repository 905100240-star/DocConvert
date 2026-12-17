"""Verify labelled algebra regions against detected lines and local formula crops."""

import re
from collections import Counter

from .inference import raster
from .mixed_detect import chunks, region
from .parse import overlap, rounded, union
from .quality import math_symbols
from .scan_math_regions import components
from .verify_math import contrast_read, linear

LABEL = re.compile(r"^\(\d{1,2}\)")
POWER_TASK = re.compile(
    r"\(\d{1,2}\)[一-鿿]{1,5}([^一-鿿]{6,48}),[一-鿿]{1,4}([a-z]\d?[a-z][+-][^一-鿿]{1,18})[一-鿿]{1,5}[。.]?"
)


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
    for text in (raw, alt):
        line = POWER_TASK.fullmatch(linear(text))
        if not line or line[2] != math_symbols(goal):
            return False
        facts = line[1].split(",")
        if len(facts) != len(pairs):
            return False
        for v, m in zip(facts, pairs):
            if not re.fullmatch(m[1] + r"[a-zA-Z0-9*°]?=" + re.escape(m[3]), v):
                return False
    return True


def decode_powers(page, models, hit, alt, locate):
    if len(hit) != 1:
        return
    raw = hit[0]["text"]
    if not POWER_TASK.fullmatch(linear(raw)) or not POWER_TASK.fullmatch(linear(alt)):
        return
    spans = list(chunks(alt))
    source = list(chunks("".join(raw.split())))
    if [expr for x, y, expr in spans] != [False, False, True, False, True, False]:
        return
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
    if agreed_powers(parts[2]["expr"], parts[4]["expr"], raw, alt):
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
    if raw.replace(".(", "·(") != val and not (
        raw == val.replace("÷", "+") and val.count("÷") == 1 and raw.count("[") == 1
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
    blocked = [
        d["box"]
        for d in layout
        if d["type"] in ("image", "table", "chart") and d["score"] > 0.5
    ]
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
            and (POWER_TASK.fullmatch(raw) or re.search(r"\)[a-z][+-][a-z]", raw))
        ):
            eligible.append(s)
    if not eligible:
        return
    budget = 8
    for box in regions:
        if not budget:
            break
        if not 5 < box.height < 32 or not 3 * box.height < box.width < 500:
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
        group = components(page, box + (-0.4, -1.7, 0.5, 1.7), dark=True)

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

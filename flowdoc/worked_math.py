"""Isolated numbered expressions in parallel columns and brace-delimited systems."""

import re
import unicodedata
from collections import Counter
from statistics import median

import cv2
import numpy as np

from .inference import raster
from .markers import ring
from .math_scan import normalize_latex
from .parse import inside, overlap, rounded
from .quality import math_symbols
from .scan_math_regions import cluster, components, extent, stacks


def number_and_body(page, region, models, context=()):
    ink = sorted(components(page, region + (-0.7, -0.7, 0.7, 0.7)), key=lambda v: v.x0)
    if len(ink) < 6:
        return
    first = ink[0]
    if first.height < 5 or first.width > 0.38 * first.height:
        return
    other = next(
        (
            b
            for b in ink[2:6]
            if first.height * 0.83 < b.height < first.height * 1.18
            and 0.78 * first.height < b.x0 - first.x0 < first.height * 1.67
            and b.width < 0.34 * first.height
            and abs(b.y0 - first.y0) < first.height * 0.18
        ),
        None,
    )
    if not other:
        return
    r = first | other
    tail = [b for b in ink if b.x0 > r.x1 - 0.1]
    if len(tail) < 3 or extent(tail).width < r.height * 2:
        return
    reads = [
        models.recognize(raster(page, (r + (-k, -k, k, k)) & page.rect, 5))
        for k in (0.4, 1.3)
    ]
    if reads[0][0] != reads[1][0] or min(q for t, q in reads) < 0.83:
        return
    label = unicodedata.normalize("NFKC", reads[0][0])
    if not re.fullmatch(r"\(\d{1,2}\)", label):
        return
    lead = trail = ""
    if context:
        braces = [
            b for b in tail if b.height > r.height * 1.75 and b.width < r.height * 0.56
        ]
        if len(braces) != 1:
            return
        start = braces[0].x0
        for s in context:
            if (
                abs(s["box"][2] - start) < r.height * 0.25
                and unicodedata.normalize("NFKC", s["text"]).startswith(label)
                and not lead
            ):
                lead = s["text"]
            elif s["box"][0] > start + 2 * r.height and not trail:
                trail = s["text"]
                tail = [b for b in tail if (b.x0 + b.x1) / 2 < s["box"][0]]
            else:
                return
        tail = [b for b in tail if b.x0 >= start]
        if not tail:
            return
    labels = []
    brace = tail[0]
    # A faint brace can break at the middle. Require independent circled row
    # labels before accepting a short isolated brace fragment.
    fragment = (
        brace.width < r.height * 0.34
        and 0.52 * r.height < brace.height < r.height
        and abs(brace.y0 + brace.y1 - r.y0 - r.y1) < 0.4 * r.height
        and extent(tail).height > 1.95 * r.height
    )
    if (brace.height > r.height * 1.7 and brace.width < r.height * 0.65) or fragment:
        rows = cluster(tail[1:], 1, r.height * 0.10)
        if not 2 <= len(rows) <= 4 or any(len(g) < 3 for g in rows):
            return
        ends = [max(g, key=lambda v: v.x1) for g in rows]
        if all(
            0.60 * r.height < v.height < 1.1 * r.height
            and 0.88 < v.width / v.height < 1.12
            for v in ends
        ):
            marks = [
                ring(
                    page,
                    models,
                    (v.x0 + v.x1) / 2,
                    v.y0 - 0.08 * v.height,
                    v.height * 1.25,
                )
                for v in ends
            ]
            if all(marks) and len(set(marks)) == len(rows):
                labels = marks
                rows = [[v for v in g if v.x0 < c.x0 - 0.1] for c, g in zip(ends, rows)]
                if any(len(g) < 3 for g in rows):
                    return
        if fragment and not labels:
            return
    elif extent(tail).height > r.height * 1.95:
        return
    else:
        rows = [tail]
    return dict(
        box=extent(ink),
        label=label,
        rows=rows,
        size=r.height,
        lead=lead,
        trail=trail,
        labels=labels,
    )


def regions(page, layout, spans, models):
    if (
        page.rect.get_area() > 900_000
        or len(spans) > 180
        or sum(len(s["text"]) for s in spans) > 1600
    ):
        return
    if sum(bool(re.search(r"[×+÷=<>≤≥²³-]", s["text"])) for s in spans) < 3:
        return
    blocked = [d["box"] for d in layout if d["type"] in ("table", "image", "chart")]
    em = median([s["size"] for s in spans if s["size"] > 5] or [10])
    for row in cluster(components(page, page.rect, 2, dark=True), 1, max(3, em * 0.23)):
        if not 10 < len(row) < 220:
            continue
        groups = cluster(row, 0, max(16, em * 1.75))
        if not 2 <= len(groups) <= 4:
            continue
        pairs = []
        for g in groups:
            r = extent(g)
            if (
                not 3.6 * em < r.width < 32 * em
                or r.height < em * 0.63
                or r.height > em * 5
            ):
                break
            if any(overlap(r, b) > 0.06 for b in blocked):
                break
            hit = [
                s
                for s in spans
                if inside(s, r + (-1, -1, 1, 1)) or overlap(s["box"], r) > 0.48
            ]
            if not hit or any(
                s["source"] != "ocr" or s.get("expr") or overlap(s["box"], r) < 0.24
                for s in hit
            ):
                break
            context = [s for s in hit if re.search(r"[一-鿿]", s["text"])]
            found = number_and_body(page, r, models, context)
            if not found:
                break
            found["hit"] = hit
            pairs.append(found)
        if len(pairs) != len(groups):
            continue
        nums = [int(p["label"][1:-1]) for p in pairs]
        if all(a + 1 == b for a, b in zip(nums, nums[1:])) and len(
            {s["id"] for p in pairs for s in p["hit"]}
        ) == sum(len(p["hit"]) for p in pairs):
            yield pairs


def crop_line(row, em):
    boxes = sorted(row, key=lambda b: b.x0)
    marker = None
    if len(boxes) > 4:
        last = boxes[-1]
        if last.height < em * 0.23 and last.width < em * 0.23:
            if boxes[-2].height < em * 0.37 and abs(boxes[-2].x0 - last.x0) < em * 0.17:
                boxes = boxes[:-2]
                marker = ";"
            elif last.x0 - max(b.x1 for b in boxes[:-1]) > em * 0.13:
                marker = "."
                boxes.pop()
    return extent(boxes), marker or ""


def rec_line(page, r, models):
    values = []
    for z in (5, 6, 4):
        t, q = models.recognize(raster(page, r, z))
        t = "".join(t.split()).replace("−", "-").replace("﹣", "-").replace("α", "a")
        if q >= 0.83 and re.fullmatch(r"[a-zA-Z0-9\-+÷×=<>≤≥().·²³⁴⁵⁶⁷⁸⁹①-⑳]+", t):
            values.append((t, q))
    if not values:
        return "", 0.0
    t, n = Counter(t for t, _ in values).most_common(1)[0]
    return (t, max(q for v, q in values if v == t)) if n >= 2 else ("", 0.0)


def reconcile(expr, text):
    """A printed sign can lose its faint vertical stroke in binarization."""
    if not text:
        return expr
    delim = r"([<>≤≥=])"
    a, b = re.split(delim, expr), re.split(delim, text)
    if len(a) > 1 and a[1::2] == b[1::2]:
        return "".join(v if i % 2 else reconcile(v, b[i]) for i, v in enumerate(a))
    plain = math_symbols(expr)
    ev = unicodedata.normalize("NFKC", text)
    operators = r"[-+÷×=]"
    if re.sub(operators, "?", plain) == re.sub(operators, "?", ev):
        signs = iter(re.findall(operators, ev))
        return re.sub(operators, lambda _: next(signs), expr)

    def local(m):
        a, op, b = m.groups()
        options = {v for v in "+-" if a + v + b in text}
        return a + (next(iter(options)) if len(options) == 1 else op) + b

    return re.sub(r"([a-z])([+-])(\d+)", local, expr)


def read_expression(page, row, em, models):
    rect, punct = crop_line(row, em)
    if min(rect.height, rect.width) < 3:
        return
    line, q = rec_line(page, rect, models)
    marker = ""
    if line and re.search("[①-⑳]$", line):
        rings = [
            c
            for c in row
            if c.x1 >= rect.x1 - 0.5
            and c.height > em * 0.58
            and 0.76 < c.width / c.height < 1.4
        ]
        if len(rings) == 1:
            marker = line[-1]
            line = line[:-1]
            rect.x1 = rings[0].x0 - 0.5
    # Flat arithmetic with a confident reading does not need a generative decoder.
    if (
        rect.height <= em * 1.09
        and q >= 0.88
        and re.fullmatch(r"[a-z0-9()+×÷=<>≤≥.-]+", line)
        and re.search("[=<>≤≥]", line)
        and re.search("[a-z]", line)
        and line.count("(") == line.count(")")
        and not re.search("[a-z]{3}", line)
    ):
        return line + marker + punct, q
    original = im = raster(page, rect, 5)
    if rect.height > em * 1.25:
        # Keep faint coloured subpixel strokes (especially the vertical in +).
        rgb = raster(page, rect, 6)
        if np.mean(np.ptp(rgb, axis=2) > 50) > 0.01:
            im = np.repeat(rgb.min(axis=2)[:, :, None], 3, axis=2)
    return decode_row(models, im, line, q, marker, punct) or (
        decode_row(models, original, line, q, marker, punct)
        if im is not original
        else None
    )


def decode_row(models, im, line, q, marker, punct):
    seen = Counter()
    scores = {}
    for pad in (5, 9, 15, 12):
        tex, score = models.formula(
            cv2.copyMakeBorder(
                im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
        )
        val = normalize_latex(tex)
        if not val or score < 0.87:
            continue
        if q >= 0.865:
            val = reconcile(val, line)
        seen[val] += 1
        scores[val] = max(score, scores.get(val, 0))
        if seen[val] >= 2 and scores[val] > 0.91:
            if (
                q > 0.94
                and "/" not in val
                and re.sub(r"\D", "", unicodedata.normalize("NFKC", line))
                != re.sub(r"\D", "", val)
            ):
                return
            return val + marker + punct, scores[val]


def rescue_rows(page, part, rows, models):
    """A separated numerator can masquerade as an extra equation in a system."""
    from .verify_math import contrast_read

    groups = part["rows"]
    if part["labels"] or part["lead"] or part["trail"]:
        return
    if (
        len(groups) == 3
        and rows[0]
        and re.search("[=<>≤≥]", rows[0][0])
        and not all(rows[1:])
    ):
        rest = groups[1] + groups[2]
        r = extent(rest)
        if (
            r.height > 2.7 * part["size"]
            or not stacks(rest, r)
            or (rows[1] and re.search("[=<>≤≥]", rows[1][0]))
        ):
            return
        kind = "system"
    elif len(groups) == 1 and not rows[0]:
        rest = groups[0]
        r = extent(rest)
        if not stacks(rest, r):
            return
        kind = "power"
    else:
        return
    obs = contrast_read(page, r, models, signed_powers=True)
    votes = Counter(a["expr"] for a in obs if a["score"] >= 0.93)
    if not votes or votes.most_common(1)[0][1] < 2:
        return
    val = votes.most_common(1)[0][0]
    if not re.search(r"\[[^/]+/[^/]+\]", val):
        return
    if kind == "system":
        if not re.search("[=<>≤≥]", val) or not re.search("[a-zA-Z]", val):
            return
        known = [
            t for t in part["hit"] if t["box"][1] >= r.y0 - 2 and t["confidence"] > 0.95
        ]
        if not known or any(
            d not in val for t in known for d in re.findall(r"\d+", t["text"])
        ):
            return
    else:
        if not re.search(r"\^\{-\d+\}", val):
            return
        raw = "".join(s["text"] for s in sorted(part["hit"], key=lambda s: s["box"][0]))
        raw = unicodedata.normalize("NFKC", raw).replace("°", "0")
        digits = re.sub(r"\D", "", raw)
        evidence = re.sub(r"\D", "", part["label"] + val)
        chars = iter(evidence)
        if (
            len(digits) < 4
            or not evidence.startswith(digits[0])
            or not all(d in chars for d in digits)
        ):
            return
    part["row_votes"] = obs
    row = (val, min(a["score"] for a in obs if a["expr"] == val))
    return [rows[0], row] if kind == "system" else [row]


def recover_worked(page, layout, spans, models, issues):
    for j, parts in enumerate(regions(page, layout, spans, models)):
        for i, part in enumerate(parts):
            hit = part["hit"]
            if any(s not in spans for s in hit):
                continue
            em = part["size"]
            rows = [read_expression(page, row, em, models) for row in part["rows"]]
            if not all(rows):
                rows = rescue_rows(page, part, rows, models) or rows
            if not all(rows):
                issues.append(
                    dict(
                        page=page.number + 1,
                        code="exercise_conflict",
                        box=rounded(part["box"]),
                    )
                )
                continue
            exprs = [v[0] for v in rows]
            if part["labels"]:
                exprs = [v + mark for v, mark in zip(exprs, part["labels"])]
            if len(exprs) > 1 and not all(re.search("[=<>≥≤]", v) for v in exprs):
                continue
            expr = ("" if part["lead"] else part["label"]) + "".join(exprs)
            text = part["lead"] + math_symbols(expr) + part["trail"]
            conflicts = [
                n
                for s in hit
                if s["confidence"] > 0.97
                for n in re.findall(r"\d{2,}", s["text"])
                if n not in text
            ]
            if conflicts:
                issues.append(
                    dict(
                        page=page.number + 1,
                        code="exercise_conflict",
                        box=rounded(part["box"]),
                    )
                )
                # A short detached OCR token can conflate ≥ and a leading 2.
                # Only override it for an independently decoded stacked fraction
                # whose entire right hand side agrees, including the units digit.
                if not (
                    len(conflicts) == 1
                    and conflicts[0].startswith("2")
                    and len(rows) == 1
                    and rows[0][1] >= 0.96
                    and "/" in expr
                    and re.search(r"≥" + conflicts[0][1:] + r"[;.]?$", expr)
                    and any(
                        re.fullmatch(conflicts[0] + r"[;；.]?", s["text"]) for s in hit
                    )
                ):
                    continue
            if any(s.get("expr") for s in hit):
                continue
            r = part["box"]
            for s in hit:
                spans.remove(s)
            spans.append(
                dict(
                    id=f"{page.number + 1}:worked.{j}.{i}",
                    box=rounded(r),
                    size=round(em, 2),
                    y=round((r.y0 + r.y1) / 2 + em * 0.33, 2),
                    text=text,
                    lead=part["lead"],
                    trail=part["trail"],
                    source="ocr",
                    vertical=False,
                    initial=hit,
                    method="worked_math",
                    expr=expr,
                    system=exprs if len(exprs) > 1 else None,
                    confidence=min(t[1] for t in rows),
                    exercise_row=j,
                    **({"row_votes": part["row_votes"]} if "row_votes" in part else {}),
                )
            )
            issues.append(
                dict(page=page.number + 1, code="exercise_review", box=rounded(r))
            )

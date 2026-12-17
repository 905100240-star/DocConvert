"""Refine scanned math proposals with physical ink, keeping source spans for audit."""

import re
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .math_scan import infer_expr
from .parse import inside, overlap, rounded
from .quality import math_symbols


def components(page, region, z=6, *, dark=False, unit=None):
    """Page-space components, aligned to the integer origin of MuPDF's raster."""
    r = fitz.Rect(region) & page.rect
    if r.is_empty or r.get_area() * z * z > 4_000_000:
        return []
    im = raster(page, r, z)
    gray = im.min(axis=2) if dark else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 165))
    x0, y0 = int(r.x0 * z), int(r.y0 * z)
    # Optional local glyph units keep noise rejection invariant to PDF zoom.
    side = z * unit / 16 if unit else z * 0.65
    area = max(1, side) if unit else z
    return [
        fitz.Rect(
            (x0 + int(x)) / z,
            (y0 + int(y)) / z,
            (x0 + int(x + w)) / z,
            (y0 + int(y + h)) / z,
        )
        for x, y, w, h, a in stats[1:]
        if a >= area and max(w, h) >= side
    ]


def extent(boxes):
    r = fitz.Rect()
    for a in boxes:
        r |= a
    return r


def cluster(boxes, axis, gap):
    groups = []
    end = 0
    for a in sorted(boxes, key=lambda b: b[axis]):
        if not groups or a[axis] > end + gap:
            groups.append([])
        groups[-1].append(a)
        end = max(end, a[axis + 2])
    return groups


def candidate(models, page, box, pattern, evidence="", *, zoom=5, observed_fractions=0):
    im = raster(page, box, zoom)
    result = infer_expr(models, im, evidence, observed_fractions=observed_fractions)
    if (
        result
        and result["votes"] >= 2
        and result["confidence"] >= 0.94
        and re.fullmatch(pattern, result["expr"])
    ):
        return result


def add_expression(page, spans, box, hit, result, em, kind, issues):
    expr = result["expr"]
    tag = f"{page.number + 1}:{kind}.{len(issues)}"
    item = dict(
        id=tag,
        box=rounded(box),
        size=round(em, 2),
        y=round((box[1] + box[3]) / 2 + em * 0.36, 2),
        text=math_symbols(expr),
        source="ocr",
        vertical=False,
        initial=hit,
        method=kind,
        **result,
    )
    for s in hit:
        spans.remove(s)
    spans.append(item)
    issues.append(dict(code=kind, page=page.number + 1, box=item["box"], ids=[tag]))
    return item


def separate_frame(page, d, spans, models, issues, em):
    """A displayed block can enclose several lines of independent calculations."""
    r = fitz.Rect(d["box"])
    if r.height < 3.5 * em or r.height > 18 * em or r.width < 6 * em:
        return
    parts = components(page, r, 4)
    if not 12 <= len(parts) <= 500:
        return
    inner = [
        b for b in parts if b.width < r.width * 0.82 and b.height < r.height * 0.82
    ]
    rows = cluster(inner, 1, em * 0.37)
    if not 2 <= len(rows) <= 8:
        return
    for row in rows:
        rect = extent(row)
        if not (em * 0.65 < rect.height < em * 3.25 and 3 * em < rect.width < 40 * em):
            continue
        hit = [s for s in spans if inside(s, rect + (-1, -1, 1, 1))]
        if not hit or any(
            s.get("expr")
            or s["source"] != "ocr"
            or re.search(r"[一-鿿①-⑳▲□]", s["text"])
            or overlap(s["box"], rect) < 0.38
            for s in hit
        ):
            continue
        ev = "".join(s["text"] for s in hit)
        if len(re.findall(r"\d", ev)) < 3:
            continue
        # A numerator or denominator detected out of sequence must not
        # participate in the same baseline veto as a genuine one-line reading.
        observed = stacks(row, rect) if len(hit) > 1 else []
        separated = observed and any(
            overlap(s["box"], stack) > 0.5
            and fitz.Rect(s["box"]).height < 0.7 * stack.height
            for s in hit
            for stack in observed
        )
        result = candidate(
            models,
            page,
            rect,
            r"[0-9×÷=+\-.,()\[\]/%:]+",
            ev,
            observed_fractions=len(observed) if separated else 0,
        )
        if not result or not re.search("[=÷×+]", result["expr"]):
            continue
        digits = re.sub(r"\D", "", result["expr"])
        if any(
            n not in digits
            for s in hit
            if s["confidence"] > 0.94
            for n in re.findall(r"\d+", s["text"])
        ):
            continue
        add_expression(page, spans, rect, hit, result, em, "math_line", issues)


def split_illustration(page, d, spans, models, issues, em):
    """An area model may join the example picture and the printed calculation."""
    r = fitz.Rect(d["box"])
    if not (
        1.45 * em < r.height < 3.6 * em and 2.2 * r.height < r.width < 8 * r.height
    ):
        return
    parts = components(page, r)
    if not 8 <= len(parts) <= 160:
        return
    left = [b for b in parts if b.width > 1.1 * em and b.height > em * 1.1]
    if not left:
        return
    picture = extent(left)
    right = [b for b in parts if b.x0 > picture.x1 + em * 0.27]
    if len(right) < 7 or picture.x0 > r.x0 + em * 0.6:
        return
    rest = extent(right)
    if (
        rest.width < 2 * em
        or len([b for b in right if b.width > 0.4 * em and b.height < 0.15 * em]) < 2
    ):
        return
    hit = [s for s in spans if inside(s, rest + (-1, -1, 1, 1))]
    if not hit or any(
        not re.fullmatch(r"[0-9=./×÷+ -]+", s["text"])
        or s.get("expr")
        or s["source"] != "ocr"
        for s in hit
    ):
        return
    result = candidate(models, page, rest, r"[0-9×÷=+\-.,()\[\]/%:]+")
    if not result or result["expr"].count("/") < 2 or "=" not in result["expr"]:
        return
    if any(n not in result["expr"] for s in hit for n in re.findall(r"\d+", s["text"])):
        return
    d["initial_box"] = d["box"]
    d["box"] = rounded([r.x0, r.y0, picture.x1 + 0.8, r.y1])
    add_expression(page, spans, rest, hit, result, em, "math_beside_figure", issues)


def stacks(parts, r, *, tolerance=0.15):
    """Find the entire numerator/bar/denominator triplet including very thin bars."""
    result = []
    for b in parts:
        if not (
            0.17 * r.height < b.width < 1.12 * r.height
            and b.height < 0.108 * r.height
            and b.width >= 3.3 * b.height
            and 0.33 * r.height < b.y0 - r.y0 < 0.67 * r.height
        ):
            continue
        g = [
            v
            for v in parts
            if b.x0 <= (v.x0 + v.x1) / 2 <= b.x1
            and 0.18 * r.height < v.height < 0.5 * r.height
            and v.width < b.width * 1.1
        ]
        above = [v for v in g if v.y1 <= b.y0 + tolerance]
        below = [v for v in g if v.y0 >= b.y1 - tolerance]
        if 1 <= len(above) <= 3 and 1 <= len(below) <= 3:
            result.append(extent(above + [b] + below))
    return sorted(result, key=lambda x: x.x0)


def loose_fraction(page, d, spans, models, issues, em):
    r = fitz.Rect(d["box"])
    if not (
        1.4 * em < r.height < 3.1 * em and 0.25 * r.height < r.width < 1.6 * r.height
    ):
        return
    if any(s.get("expr") and overlap(s["box"], r) > 0.2 for s in spans):
        return
    margin = em / 8
    area = (r + (-margin, 0, margin, 0)) & page.rect
    zoom = 96 / em
    parts = components(page, area, zoom, unit=em)
    bars = stacks(parts, r, tolerance=1 / zoom)
    if not 1 <= len(bars) <= 2:
        return
    rect = extent(bars)
    hit = [
        s
        for s in spans
        if inside(s, rect + (-margin / 2, -margin / 2, margin / 2, margin / 2))
        or overlap(s["box"], rect) > 0.4
    ]
    if any(
        s.get("expr")
        or s["source"] != "ocr"
        or not re.fullmatch(r"[0-9.：:°*。，,;；]+", s["text"])
        for s in hit
    ):
        return
    if any(overlap(rect, s["box"]) > 0.24 and s not in hit for s in spans):
        return
    if len(bars) == 2:
        points = [
            b
            for b in parts
            if b.x0 > bars[0].x1 and b.x1 < bars[1].x0 and b.width < 0.17 * em * 1.4
        ]
        if len(points) != 2 or abs(points[0].x0 - points[1].x0) > 0.12 * em:
            return
    pattern = r"\[\d{1,3}/[1-9]\d{0,2}\]"
    if len(bars) == 2:
        pattern += ":" + pattern
    result = candidate(models, page, rect, pattern, zoom=6)
    if not result:
        result = candidate(models, page, area, pattern)
    if not result:
        return
    expr = result["expr"]
    groups = re.findall(r"\[(\d+)/(\d+)\]", expr)
    nums = [math_symbols(expr).replace(":", "")] + [
        "".join(seq) for seq in zip(*groups)
    ]
    if any(
        not any(n in seq for seq in nums)
        for s in hit
        for n in re.findall(r"\d+", s["text"])
    ):
        return
    # A small neighboring stroke might be punctuation, a unit, a degree
    # symbol or dirt. Geometry cannot tell which character was printed.
    # Require a unique matching source suffix and retain its exact glyph.
    suffix = ""
    marks = [m[0] for s in hit if (m := re.search(r"[^0-9]+$", s["text"]))]
    if marks and len(bars) != 1:
        return
    if len(bars) == 1:
        extra = [
            b
            for b in parts
            if b.x0 > rect.x1
            and b.width < em * 0.38
            and b.y0 > r.y0 + r.height * 0.5
            and b.y1 < r.y1
            and b.height < em * 0.38
            and b.x1 < area.x1 - 1 / zoom
        ]
        if marks or extra:
            if len(extra) != 1 or len(marks) != 1 or len(marks[0]) != 1:
                return
            suffix = marks[0]
            rect |= extra[0]
    item = add_expression(
        page, spans, rect, hit, result, em, "fraction_recovered", issues
    )
    if suffix:
        spans.append(
            dict(
                id=item["id"] + "R",
                box=rounded(extra[0]),
                text=suffix,
                source="ocr",
                size=em,
                vertical=False,
                confidence=0.8,
                y=item["y"],
                method="fraction_punctuation",
            )
        )


def refine_math(page, layout, spans, models, issues):
    em = median([s["size"] for s in spans if s["size"] > 5] or [9])
    blocked = [v["box"] for v in layout if v["type"] in ("table", "chart", "image")]
    for d in layout:
        if d["score"] < 0.5:
            continue
        if d["type"] == "image" and d["score"] >= 0.58:
            split_illustration(page, d, spans, models, issues, em)
        elif any(overlap(d["box"], b) > 0.35 for b in blocked):
            continue
        elif d["type"] == "display_formula":
            separate_frame(page, d, spans, models, issues, em)
        elif d["type"] == "inline_formula":
            loose_fraction(page, d, spans, models, issues, em)
    for d in layout:
        if (
            d["type"] == "inline_formula"
            and d["score"] >= 0.60
            and not any(overlap(d["box"], b) > 0.2 for b in blocked)
        ):
            variable_fraction(page, d, spans, models, issues, em)
    simple_equations(page, spans, models, issues, em, blocked)
    prefix_recheck(page, spans, models, issues, em, blocked)


def variable_fraction(page, d, spans, models, issues, em):
    """Recover a mixed prose/math line only with matching left and right contexts."""
    r = fitz.Rect(d["box"])
    if not (1.55 * em < r.height < 3 * em and 5 * em < r.width < 18 * em):
        return
    hit = [
        s
        for s in spans
        if inside(s, r) or overlap(s["box"], r) > 0.2 or overlap(r, s["box"]) > 0.14
    ]
    if not 2 <= len(hit) <= 10 or any(
        s["source"] != "ocr" or s.get("expr") for s in hit
    ):
        return
    left = [s for s in hit if s["box"][0] < r.x0 - em]
    right = [s for s in hit if s["box"][2] > r.x1 + 0.24 * em]
    if len(left) != 1 or len(right) != 1 or left == right:
        return
    a, b = left[0], right[0]
    prefix = re.match(r"^(.*[一-鿿])([a-zA-Z0-9×÷+=-]{4,})$", a["text"])
    suffix = re.fullmatch(r"(.+?)([。.，,])", b["text"])
    if not prefix or not suffix:
        return
    result = candidate(models, page, r, r"[a-zA-Z÷×=+\[\]/0-9()≠.-]+")
    if not result:
        return
    expr = result["expr"]
    if (
        not expr.startswith(prefix[2].rstrip("-"))
        or not expr.endswith(suffix[1].lstrip("-"))
        or "/" not in expr
    ):
        return
    if any(n not in expr for s in hit for n in re.findall(r"\d+", s["text"])):
        return
    add_expression(page, spans, r, hit, result, em, "math_context", issues)
    spans.extend(
        [
            dict(a, box=[*a["box"][:2], r.x0 - 0.1, a["box"][3]], text=prefix[1]),
            dict(b, box=[r.x1 + 0.1, *b["box"][1:]], text=suffix[2]),
        ]
    )


def simple_equations(page, spans, models, issues, em, blocked):
    import unicodedata

    def canon(s):
        return re.sub(
            r"(?<=[a-zA-Z\d)%])X(?=[a-zA-Z\d(])",
            "×",
            "".join(unicodedata.normalize("NFKC", s).split()),
        )

    for s in list(spans):
        txt = canon(s["text"])
        parts = re.fullmatch(r"([A-H]\.|\[[A-H]\])?([a-z0-9()×÷%=+.-]{5,48})", txt)
        if (
            not parts
            or s.get("expr")
            or s["source"] != "ocr"
            or s.get("vertical")
            or not re.search("[×÷=]", txt)
            or parts[2].count("(") != parts[2].count(")")
            or any(overlap(s["box"], b) > 0.2 for b in blocked)
        ):
            continue
        if not parts[1] and ("=" not in txt or txt[0] in "=." or txt[-1] in "=×÷"):
            continue
        rect = fitz.Rect(s["box"])
        if rect.height > em * 1.9 or rect.width < em * 3:
            continue
        vals = [models.recognize(raster(page, rect, z)) for z in (5, 7)]
        if any(canon(t) != txt or q < 0.93 for t, q in vals):
            continue
        expr = parts[2]
        if re.search("[a-z]{3}", expr):
            continue
        if parts[1]:
            x = min(rect.x1 - em, rect.x0 + em * 1.3)
            spans.append(
                dict(
                    s,
                    id=s["id"] + ".choice",
                    box=rounded([rect.x0, rect.y0, x, rect.y1]),
                    text=parts[1],
                )
            )
            rect.x0 = x
        add_expression(
            page,
            spans,
            rect,
            [s],
            dict(expr=expr, confidence=min(q for t, q in vals), votes=2),
            em,
            "short_equation",
            issues,
        )


def prefix_recheck(page, spans, models, issues, em, blocked):
    """Recover a detached question label only when it is visible at the left edge."""
    import unicodedata

    for s in list(spans):
        if (
            not s.get("expr")
            or s["source"] != "ocr"
            or s["expr"].startswith(("(", "（"))
        ):
            continue
        r = fitz.Rect(s["box"])
        cy = (r.y0 + r.y1) / 2
        if r.x0 < em * 2.2 or r.width < em * 3:
            continue
        peers = [
            a
            for a in spans
            if a.get("expr")
            and abs(sum(a["box"][1::2]) / 2 - cy) < 0.4 * em
            and re.match(r"^\(\d{1,2}\)", a["expr"])
        ]
        if not peers:
            continue
        box = fitz.Rect(r.x0 - em * 2, cy - em * 0.85, r.x0, cy + em * 0.85)
        if any(overlap(box, b) > 0.05 for b in blocked) or any(
            a is not s and overlap(a["box"], box) > 0.15 for a in spans
        ):
            continue
        choices = []
        for offset, z in ((0, 6), (0.15, 5), (-0.1, 6)):
            t, q = models.recognize(raster(page, box + (-offset * em, 0, 0, 0), z))
            v = unicodedata.normalize("NFKC", t).replace(" ", "")
            if re.fullmatch(r"\(\d{1,2}\)", v) and q > 0.93:
                choices.append(v)
        if len(choices) < 2 or len(set(choices)) != 1:
            continue
        if any(a["expr"].startswith(choices[0]) for a in peers):
            continue
        s.update(
            initial=[dict(s)],
            box=rounded(box | r),
            expr=choices[0] + s["expr"],
            text=choices[0] + s["text"],
            prefix=choices[0],
        )
        issues.append(
            dict(page=page.number + 1, code="verified_prefix", box=rounded(box))
        )

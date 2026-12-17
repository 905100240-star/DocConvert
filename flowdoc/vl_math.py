"""Conservative last pass for unresolved scan regions, before flow planning."""

import re
import unicodedata
from statistics import median

import numpy as np
import pymupdf as fitz
from PIL import Image

from .inference import raster
from .math_scan import normalize_latex
from .paddle_vl import LocalVL
from .parse import overlap, rounded
from .quality import math_symbols
from .scan_math_regions import cluster, components, extent
from .unirec_math import FRACTION, LABEL, split_line, verify_fractions
from .verify_math import linear
from .worked_math import number_and_body

OPERATIONS = re.compile(r"[÷×·=+-]")
PANELS = re.compile(
    r"(?P<label>\(\d{1,2}\))?(?P<brace>\\\{)?\\begin\{(?P<env>cases|array|aligned|matrix)\}"
    r"(?:\{[lcr]\})?(?P<first>[^&]*?)\\\\(?P<second>[^&]*?)\\end\{(?P=env)\}"
    r"\.?(?P<end>\([一-鿿]{2,16}\)|[;.])?"
)


def clean(text):
    t = unicodedata.normalize("NFKC", text).replace("−", "-")
    t = re.sub(r"\\(?:left|right|quad|qquad)\b", "", t)
    # Preserve command boundaries before removing the whitespace in "\geq x".
    t = re.sub(r"\\geq?(?![a-zA-Z])", "≥", t)
    t = re.sub(r"\\leq?(?![a-zA-Z])", "≤", t)
    return "".join(t.split())


def system_read(text, label):
    """Require one explicit brace and exactly two unambiguous relations."""
    t = clean(text)
    t = re.sub(r"\\text\{([一-鿿]+)\}", r"\1", t)
    t = re.sub(r"\\[()[\]]|[$&]", "", t)
    m = PANELS.fullmatch(t)
    if (
        not m
        or (m["label"] and m["label"] != label)
        or (not m["brace"] and m["env"] != "cases")
    ):
        return
    rows = []
    for k in ("first", "second"):
        body = m[k]
        if r"\\" in body or re.search(r"\\(?![dt]?frac)", body):
            return
        # Keep printed parentheses in a numerator, including its grouping.
        body = re.sub(
            r"\\[dt]?frac\{(\([a-zA-Z0-9+-]+\))\}\{([1-9]\d*)\}",
            r"[\1/\2]",
            body,
        )
        expr = normalize_latex(body)
        if not expr or not re.fullmatch(
            r"[a-zA-Z0-9()+\[\]/-]+[=<>≥≤][a-zA-Z0-9()+\[\]/-]+", expr
        ):
            return
        if not re.search("[a-zA-Z]", expr) or re.search(
            r"[+-][=<>≥≤]|[+-]$|[=<>≥≤]\+", expr
        ):
            return
        rows.append(expr)
    return rows, m["end"] or ""


def divided(page, box):
    """Count a short horizontal stroke with centered, separate dots on both sides."""
    ink = components(page, box + (-1, -1, 1, 1), z=8, dark=True)
    bars = []
    for bar in ink:
        w = bar.width
        if not 0.28 * box.height < w < 0.82 * box.height or w < 4 * bar.height:
            continue
        dx = (bar.x0 + bar.x1) / 2
        dy = (bar.y0 + bar.y1) / 2
        points = [
            (c.y0 + c.y1) / 2 - dy
            for c in ink
            if 0.10 * w < c.width < 0.4 * w
            and 0.10 * w < c.height < 0.4 * w
            and abs((c.x0 + c.x1) / 2 - dx) < 0.14 * w
        ]
        if (
            sum(0.16 * w < y < 0.51 * w for y in points) == 1
            and sum(-0.51 * w < y < -0.16 * w for y in points) == 1
        ):
            bars.append(rounded(bar))
    return bars


def panels(page, spans, models, blocked):
    # Re-check only untouched numbered systems with an actual printed brace.
    if (
        len(spans) > 180
        or page.rect.get_area() > 900000
        or not any(LABEL.match(linear(s["text"])) and not s.get("expr") for s in spans)
    ):
        return
    em = median([s["size"] for s in spans if s["size"] > 5] or [10])
    for ink in cluster(components(page, page.rect, 2, dark=True), 1, max(3, em * 0.23)):
        groups = cluster(ink, 0, max(16, em * 1.75))
        if not 2 <= len(groups) <= 4:
            continue
        for g in groups:
            area = extent(g)
            if (
                not 1.75 * em <= area.height <= 6 * em
                or not 3 * em < area.width < 32 * em
            ):
                continue
            if any(overlap(area, b) > 0.06 for b in blocked):
                continue
            hit = [s for s in spans if overlap(s["box"], area) > 0.12]
            if not hit or any(
                s["source"] != "ocr"
                or s.get("parts")
                or s.get("vertical")
                or s.get("system")
                or (s.get("expr") and s.get("method") != "short_equation")
                or overlap(s["box"], area) < 0.37
                or re.search("[①-⑳]", s["text"])
                for s in hit
            ):
                continue
            context = [s for s in hit if re.search("[一-鿿]{2}", s["text"])]
            part = number_and_body(page, area, models, context)
            if not part or len(part["rows"]) < 2 or part["lead"] or part["labels"]:
                continue
            # Never absorb a detached caption or a diagram label.
            if any(s["text"] != part["trail"] for s in context):
                continue
            yield part, hit


def panel_proof(part, hit, vl_text, uni):
    label = part["label"]
    candidate = system_read(vl_text, label)
    if not candidate:
        return
    rows, trail = candidate
    if any(s.get("expr") and s["expr"] not in rows for s in hit):
        return
    if not any(
        s["text"] == label
        or linear(s["text"]) == label
        or linear(s["text"]) == label[1:-1]
        for s in hit
    ):
        return
    if part["trail"]:
        # The two region decoders must confirm the complete note, allowing at
        # most one OCR substitution, e.g. two visually similar Chinese glyphs.
        old = linear(part["trail"])
        if (
            not trail
            or len(old) != len(trail)
            or sum(a != b for a, b in zip(old, trail)) > 1
        ):
            return
    elif trail not in ("", ";", "."):
        return
    other = system_read(uni[0], label)
    if (
        uni[1] < 0.86
        or not other
        or other[0] != rows
        or (part["trail"] and other[1] != trail)
    ):
        return
    for s in hit:
        if s.get("confidence", 0) >= 0.97:
            # A pre-existing complete relation must not silently change.
            v = linear(s["text"]).strip("[]*")
            if re.fullmatch(r"[a-zA-Z0-9()+-]+=[a-zA-Z0-9()+-]+", v) and v not in rows:
                return
    if rows[0].count("=") != rows[1].count("="):
        return
    return rows, part["trail"] if linear(part["trail"]) == trail else trail


def line_parts(text):
    # Convert only simple unbraced exponents. No TeX is executed.
    t = re.sub(r"\^\s*([a-zA-Z0-9])(?![0-9])", r"^{\1}", text.strip())
    t = re.sub(r"[.;。；](?=\\\]$|$)", "", t)
    if not any(k in t for k in (r"\(", r"\[")):
        t = r"\[" + t + r"\]"
    return split_line(t)


def flatten(parts):
    return linear("".join(p["text"] for p in parts))


def line_proof(page, b, raw, parts, models, uni):
    """Require independent text reads and verify fraction digits and division ink."""
    target = flatten(parts)
    annotated = linear("".join(p.get("expr", p["text"]) for p in parts))
    if "^{" not in annotated or len(FRACTION.findall(annotated)) > 4:
        return
    if not re.search("[a-zA-Z]", target) or len(target) > 150:
        return
    initial = linear(raw)
    if LABEL.match(target) is not None and (
        not LABEL.match(initial) or LABEL.match(initial)[0] != LABEL.match(target)[0]
    ):
        return
    structure = annotated
    corroborated = any(
        q >= 0.85
        and other
        and linear("".join(p.get("expr", p["text"]) for p in other)) == structure
        for other, q in uni
    )
    bars = divided(page, b) if "÷" in target else []
    if len(bars) != target.count("÷"):
        return
    if not bars and not corroborated:
        return
    reads = []
    for pad, z in ((1.5, 4), (2, 4), (0, 5), (0, 6)):
        t, q = models.recognize(
            raster(page, (b + (-pad, -pad, pad, pad)) & page.rect, z)
        )
        if q >= 0.85:
            reads.append((t, q))
    if not reads:
        return
    stacked = FRACTION.search(annotated)
    if stacked:
        if not corroborated:
            return
        # Fraction bars often turn into dashes in single-baseline OCR.
        chunks = FRACTION.split(re.sub(r"\^\{([^{}]+)\}", r"\1", annotated))[::3]
        pattern = r"(?:[a-zA-Z_?0-9-])?".join(re.escape(x) for x in chunks)
        if not any(re.fullmatch(pattern, linear(t)) for t, q in reads):
            return
        proof = verify_fractions(page, b, parts, models)
        if not proof:
            return
    else:
        proof = []
        matching = [(t, q) for t, q in reads if linear(t) == target]
        if not matching or (bars and not corroborated and len(matching) < 2):
            return
        if not corroborated and not any(
            re.search("[²³⁴⁵⁶⁷⁸⁹]", t) for t, q in matching
        ):
            return
        if re.findall("[一-鿿]+", initial) != re.findall("[一-鿿]+", target):
            return
        for t, q in reads:
            if q >= 0.96 and OPERATIONS.findall(linear(t)) != OPERATIONS.findall(
                target
            ):
                return
        if not bars and OPERATIONS.findall(initial) != OPERATIONS.findall(target):
            return
    return dict(
        rec6=reads, division_bars=bars, fractions=proof, unirec_agreed=corroborated
    )


def region_image(page, box, pad=2):
    return Image.fromarray(raster(page, (box + (-pad, -pad, pad, pad)) & page.rect, 4))


def sign_candidate(s):
    """One conflicting inequality glyph, supported by OCR in the same row."""
    rows = s.get("system") or []
    if (
        len(rows) != 2
        or s.get("method") != "worked_math"
        or s.get("lead")
        or s.get("trail")
        or s.get("vertical")
        or s.get("source") != "ocr"
        or s.get("math_evidence")
    ):
        return
    label = LABEL.match(s.get("expr", ""))
    if not label or s["expr"] != label[0] + "".join(rows):
        return
    b = fitz.Rect(s["box"])
    variants = []
    for item in s.get("initial", []):
        if item.get("confidence", 0) < 0.92 or not item.get("box"):
            continue
        region = fitz.Rect(item["box"])
        row = int(region.y0 + region.y1 > b.y0 + b.y1)
        for old, new in (("≤", "<"), ("≥", ">"), ("<", "≤"), (">", "≥")):
            if (
                new in linear(item["text"])
                and new not in s["expr"]
                and s["expr"].count(old) == 1
                and old in rows[row]
            ):
                variants.append([r.replace(old, new) for r in rows])
    if len(variants) == 1:
        return label[0], variants[0]


def division_candidate(s):
    """Recover a single +/÷ conflict without changing an exponent or coefficient."""
    trace = s.get("verification") or {}
    prior = s.get("initial") or []
    if (
        not trace
        or trace.get("selected")
        or len(prior) != 1
        or not s.get("expr")
        or s.get("parts")
        or s.get("system")
        or s.get("source") != "ocr"
        or s.get("vertical")
        or not isinstance(prior[0], dict)
        or not prior[0].get("box")
    ):
        return
    old = linear(s["expr"])
    raw = linear(prior[0]["text"])
    label = LABEL.match(raw)
    if not label or raw.count("÷") != 1 or "÷" in old or LABEL.match(old):
        return
    votes = [
        v
        for v in trace.get("candidates", [])
        if v["view"] == "dark" and v["score"] >= 0.94
    ]
    if len({v["scale"] for v in votes}) < 2 or len({v["expr"] for v in votes}) != 1:
        return
    new = votes[0]["expr"]
    if new.count("÷") != 1 or new.replace("÷", "+") != old:
        return
    reads = trace.get("ocr", [])
    if len(reads) < 2 or any(
        q < 0.85 or linear(t).rstrip(",，") != linear(math_symbols(new))
        for t, q in reads
    ):
        return
    return label[0], new, fitz.Rect(prior[0]["box"])


class ScanAdvisor:
    """One lazy model per document. A VL failure cannot discard OCR content."""

    def __init__(self):
        self.model = None
        self.failed = False
        self.logs = []

    def read(self, page, box, task, kind, pad=2):
        self.remaining -= 1
        record = dict(
            page=page.number + 1, box=rounded(box), kind=kind, task=task, accepted=False
        )
        self.logs.append(record)
        try:
            if self.model is None:
                self.model = LocalVL()
            result = self.model.read(region_image(page, box, pad), task, limit=124)
        except Exception as exc:
            self.failed = True
            record.update(reason="vl_unavailable", error=type(exc).__name__)
            self.model = None
            return None, record
        record.update(result)
        if not result["complete"] or not result["text"] or "\ufffd" in result["text"]:
            record["reason"] = "vl_incomplete"
            return None, record
        record["reason"] = "vl_conflict"
        return result["text"], record

    def divisions(self, page, spans, models, blocked):
        for s in spans:
            if self.failed or not self.remaining:
                return
            candidate = division_candidate(s)
            if not candidate:
                continue
            label, body, b = candidate
            if any(overlap(b, v) > 0.06 for v in blocked) or any(
                v is not s and overlap(v["box"], b) > 0.1 for v in spans
            ):
                continue
            number = fitz.Rect(b.x0, b.y0, s["box"][0] - 2, b.y1)
            if (
                not 0.6 * b.height < number.width < 2.5 * b.height
                or len(divided(page, b)) != 1
            ):
                continue
            reads = [models.recognize(raster(page, number, z)) for z in (4, 5)]
            if any(linear(t) != label or q < 0.93 for t, q in reads):
                continue
            text, record = self.read(page, b, "formula", "division")
            if not text:
                continue
            tex = re.sub(r"^\\\[|\\\]$", "", text.strip())
            expr = normalize_latex(tex)
            if not expr or linear(expr) not in (body, label + body):
                continue
            value = label + body + re.search(r"[.;。；]*$", s["expr"])[0]
            s.update(
                expr=value,
                text=math_symbols(value),
                box=rounded(b),
                method="verified_math",
                initial=[s.copy()],
                math_evidence=[dict(model="paddle_vl", label=reads, body=body)],
            )
            s.pop("latex", None)
            s["verification"] = dict(s["verification"], selected=body)
            record.update(reason="paddle_vl", accepted=True)

    def signs(self, page, spans, uni, blocked):
        for s in spans:
            if self.failed or not self.remaining:
                return
            candidate = sign_candidate(s)
            if not candidate:
                continue
            b = fitz.Rect(s["box"])
            if any(overlap(b, v) > 0.06 for v in blocked):
                continue
            label, rows = candidate
            other = uni.read(np.asarray(region_image(page, b)), limit=132)
            if other[1] < 0.86 or system_read(other[0], label) != (rows, ""):
                continue
            text, record = self.read(page, b, "formula", "sign")
            if not text or system_read(text, label) != (rows, ""):
                continue
            expr = label + "".join(rows)
            s.update(
                system=rows,
                expr=expr,
                text=math_symbols(expr),
                math_evidence=[
                    dict(
                        model="paddle_vl", unirec=other, previous=s["system"], rows=rows
                    )
                ],
            )
            record.update(reason="paddle_vl", accepted=True)

    def systems(self, page, spans, models, uni, blocked):
        for part, hit in panels(page, spans, models, blocked):
            if self.failed or not self.remaining:
                return
            label = part["label"]
            b = part["box"]
            # Use full region first, falling back to a tighter crop without
            # the independently checked item number.
            tight = fitz.Rect(
                min(extent(q).x0 for q in part["rows"]) - part["size"] * 0.62,
                b.y0 - 2,
                b.x1 + 1.5,
                b.y1 + 2,
            )
            for image in [region_image(page, b), region_image(page, tight, 0)]:
                other = uni.read(np.asarray(image), limit=132)
                if other[1] >= 0.86 and system_read(other[0], label):
                    break
            else:
                continue
            # Give stacked parentheses a rounded crop. A tight
            # right edge can cause the decoder to merge adjacent fractions.
            crop = b
            if re.search(r"\\frac\s*\{\s*(?:\\left)?\(", other[0]):
                crop = fitz.Rect(b.irect) + (0.5, 0.5, 1, 0.5)
            text, record = self.read(page, crop, "formula", "system")
            if not text:
                continue
            match = panel_proof(part, hit, text, other)
            if not match:
                continue
            rows, trail = match
            expr = label + "".join(rows)
            em = part["size"]
            item = dict(
                id=hit[0]["id"],
                source="ocr",
                method="worked_math",
                box=rounded(b),
                size=round(em, 2),
                y=round((b.y0 + b.y1) / 2 + em * 0.33, 2),
                confidence=other[1],
                vertical=False,
                initial=hit,
                expr=expr,
                system=rows,
                lead="",
                trail=trail,
                text=math_symbols(expr) + trail,
                math_evidence=[dict(model="paddle_vl", unirec=other, rows=rows)],
            )
            for s in hit:
                spans.remove(s)
            spans.append(item)
            record.update(reason="paddle_vl", accepted=True)

    def lines(self, page, spans, models, uni, blocked, issues):
        flagged = {
            tuple(i["box"])
            for i in issues
            if i.get("page") == page.number + 1
            and i.get("reason", "").startswith("unirec_")
        }
        for s in list(spans):
            if self.failed or not self.remaining:
                break
            if (
                s not in spans
                or s["source"] != "ocr"
                or s.get("expr")
                or s.get("parts")
                or s.get("method")
                or s.get("vertical")
            ):
                continue
            b = fitz.Rect(s["box"])
            raw = s["text"]
            flagged_line = tuple(s["box"]) in flagged
            if not (flagged_line or "÷" in raw):
                continue
            if (
                not 6 <= b.height <= 36
                or not 3 * b.height <= b.width <= 540
                or not re.search("[a-zA-Z]", raw)
            ):
                continue
            if any(overlap(b, v) > 0.06 for v in blocked) or any(
                v is not s and overlap(v["box"], b) > 0.1 for v in spans
            ):
                continue
            label = None
            if not LABEL.match(linear(raw)):
                markers = [
                    v
                    for v in spans
                    if v["source"] == "ocr"
                    and not v.get("expr")
                    and not v.get("parts")
                    and LABEL.fullmatch(linear(v["text"]))
                    and 0 <= b.x0 - v["box"][2] < b.height * 1.4
                    and abs(v["box"][1] - b.y0) < 0.4 * b.height
                ]
                if len(markers) != 1:
                    continue
                label = markers[0]
            mixed = bool(re.search("[一-鿿]{2}", raw))
            text, record = self.read(
                page,
                b,
                "ocr" if mixed else "formula",
                "mixed" if mixed else "expression",
                2 if mixed else 1.5,
            )
            if not text:
                continue
            parts = line_parts(text)
            if (
                not parts
                or (mixed and len(parts) < 2)
                or (not mixed and (len(parts) != 1 or not parts[0].get("expr")))
            ):
                continue
            if label and (LABEL.match(flatten(parts)) or not parts[0].get("expr")):
                continue
            if not label and not LABEL.match(flatten(parts)):
                continue
            proof = []
            if mixed or "÷" not in flatten(parts):
                for pad, z in [(2, 4), (1.5, 4)]:
                    t, q = uni.read(
                        raster(page, (b + (-pad, -pad, pad, pad)) & page.rect, z)
                    )
                    proof.append((line_parts(t), q))
                    if (
                        proof[-1][0]
                        and q >= 0.85
                        and flatten(proof[-1][0]) == flatten(parts)
                    ):
                        break
            verified = line_proof(page, b, raw, parts, models, proof)
            if not verified:
                continue
            initial = [s.copy()]
            if label:
                initial.insert(0, label)
                prefix = linear(label["text"])
                parts[0]["text"] = prefix + parts[0]["text"]
                parts[0]["expr"] = prefix + parts[0]["expr"]
                b |= fitz.Rect(label["box"])
                spans.remove(label)
            if raw.strip()[-1:] in (".", "。", ";", "；"):
                parts.append(dict(text=raw.strip()[-1]))
            s.update(
                method="inline_algebra",
                initial=initial,
                box=rounded(b),
                parts=parts,
                text="".join(p["text"] for p in parts),
                math_evidence=[dict(model="paddle_vl", unirec=proof, **verified)],
            )
            record.update(reason="paddle_vl", accepted=True)

    def apply(self, page, spans, layout, models, uni, issues):
        if self.failed:
            return
        self.remaining = 4
        start = len(self.logs)
        blocked = [
            v["box"]
            for v in layout
            if v["type"]
            in ("image", "table", "chart", "seal", "header_image", "footer_image")
            and v["score"] > 0.46
        ]
        self.lines(page, spans, models, uni, blocked, issues)
        self.divisions(page, spans, models, blocked)
        self.signs(page, spans, uni, blocked)
        if not self.failed and self.remaining:
            self.systems(page, spans, models, uni, blocked)
        for note in self.logs[start:]:
            # Retain the rejected reading in the trace. Do not recommend review
            # for a stale conflict when independent evidence resolved it.
            if note["accepted"]:
                issues[:] = [
                    item
                    for item in issues
                    if not (
                        item.get("page") == page.number + 1
                        and item.get("box") == note["box"]
                        and (
                            item.get("reason", "").startswith("unirec_")
                            or item.get("code") == "exercise_conflict"
                        )
                    )
                ]
            issues.append(
                dict(
                    page=page.number + 1,
                    box=note["box"],
                    code="verified_math" if note["accepted"] else "math_uncertain",
                    reason=note["reason"],
                )
            )
        if any(item["accepted"] for item in self.logs[start:]):
            align_partners(spans)

    def summary(self):
        return dict(
            calls=len(self.logs),
            accepted=sum(r["accepted"] for r in self.logs),
            init_s=getattr(self.model, "init_s", 0),
            recognition_s=round(sum(r.get("seconds", 0) for r in self.logs), 3),
            failed=self.failed,
            regions=self.logs,
        )


def align_partners(spans):
    """Recover a shared exercise row so each sibling remains a separate cell."""

    def number(s):
        m = LABEL.match(linear(s["text"]))
        return int(m[0][1:-1]) if m else None

    for s in spans:
        if (
            not any(
                v.get("model") == "paddle_vl"
                for v in s.get("math_evidence", [])
                if isinstance(v, dict)
            )
            or "exercise_row" in s
            or not number(s)
        ):
            continue
        b = fitz.Rect(s["box"])
        peers = [
            v
            for v in spans
            if v is not s
            and number(v)
            and (v.get("expr") or v.get("parts"))
            and abs((v["box"][1] + v["box"][3]) - (b.y0 + b.y1)) < s["size"]
            and (
                (number(v) == number(s) + 1 and v["box"][0] > b.x1 + s["size"])
                or (number(v) == number(s) - 1 and v["box"][2] < b.x0 - s["size"])
            )
        ]
        if len(peers) != 1:
            continue
        partner = peers[0]
        if "exercise_row" not in partner:
            partner["exercise_row"] = 1 + max(
                (v.get("exercise_row", -1) for v in spans), default=-1
            )
        s["exercise_row"] = partner["exercise_row"]

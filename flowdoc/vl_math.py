"""Conservative last pass for unresolved scan regions, before flow planning."""

import re
import unicodedata

import pymupdf as fitz
from PIL import Image

from .math_context import (
    DETAIL_PX,
    GRID_PX,
    LINE_PX,
    MARGIN,
    body_size,
    divided,
    expand,
    ink,
    line_region,
    prose,
    protected,
    sample,
)
from .math_scan import normalize_latex
from .math_segments import verified_segments
from .paddle_vl import LocalVL
from .parse import overlap, rounded
from .quality import math_symbols
from .scan_math_regions import cluster, extent
from .unirec_math import (
    FRACTION,
    LABEL,
    source_connectors,
    split_line,
    verify_fractions,
)
from .verify_math import linear
from .worked_math import number_and_body

OPERATIONS = re.compile(r"[÷×·=+-]")
PANELS = re.compile(
    r"(?P<label>\(\d{1,2}\))?(?P<brace>\\\{)?\\begin\{(?P<env>cases|array|aligned|matrix)\}"
    r"(?:\{[lcr]\})?(?P<first>[^&]*?)\\\\(?P<second>[^&]*?)\\end\{(?P=env)\}"
    r"\.?(?P<end>\([^\W\d_]+\)|[;.])?"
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
    t = re.sub(r"\\text\{([^\W\d_]+)\}", r"\1", t)
    # Strip only balanced math wrappers; a stray separator must not
    # silently join separate columns or splice digits into a new number.
    for left, right in ((r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if left in t or right in t:
            if not (t.startswith(left) and t.endswith(right)):
                return
            t = t[len(left) : -len(right)]
            break
    t = re.sub(r"(?<=[=<>≤≥])&|&(?=[=<>≤≥])", "", t)
    t = re.sub(r"(\\begin\{aligned\}|\\\\)&", r"\1", t)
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


def panels(page, spans, models, blocked):
    # A brace can stand alone or be one of several items in a column.
    # Evidence of an item number and a printed brace is required below.
    if not any(
        s["source"] == "ocr" and LABEL.match(linear(s["text"])) and not s.get("expr")
        for s in spans
    ):
        return
    em = body_size(spans)
    strokes = ink(page, page.rect, em, pixels=LINE_PX / 2)
    for row in cluster(strokes, 1, em / 4):
        groups = cluster(row, 0, 1.75 * em)
        for g in groups:
            area = extent(g)
            if (
                not 1.75 * em <= area.height <= 6 * em
                or not 3 * em < area.width < 32 * em
            ):
                continue
            if any(expand(area, em).intersects(fitz.Rect(b)) for b in blocked):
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
            context = [s for s in hit if prose(s["text"])]
            part = number_and_body(page, area, models, context, unit=em)
            if not part or len(part["rows"]) != 2 or part["lead"] or part["labels"]:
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
        # The math pass cannot change a prose annotation by edit distance.
        if linear(part["trail"]) != trail:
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
            if (
                re.fullmatch(r"[a-zA-Z0-9()+-]+[=<>≤≥][a-zA-Z0-9()+-]+", v)
                and v not in rows
            ):
                return
    if rows[0].count("=") != rows[1].count("="):
        return
    return rows, part["trail"] or trail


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
    # All prose is protected, even on a line with stacked fractions.
    if not source_connectors(raw, parts):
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
    for margin, pixels in (
        (MARGIN, LINE_PX),
        (2 * MARGIN, LINE_PX),
        (0, GRID_PX),
        (0, DETAIL_PX),
    ):
        t, q = models.recognize(sample(page, b, margin=margin, pixels=pixels))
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


def region_image(page, box, em=None):
    return Image.fromarray(sample(page, box, em=em))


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
    old_label = LABEL.match(old)
    if old_label and (not label or old_label[0] != label[0]):
        return
    if raw.count("÷") != 1 or "÷" in old or prose(raw):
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
    # Missing number and operator conflict need separate evidence.
    if old_label:
        return "", new, fitz.Rect(s["box"])
    return (label[0] if label else ""), new, fitz.Rect(prior[0]["box"])


class ScanAdvisor:
    """One lazy model per document. A VL failure cannot discard OCR content."""

    def __init__(self):
        self.model = None
        self.failed = False
        self.logs = []
        self.remaining = 0
        self._advisory_pages = set()
        self._advisory_failed = False

    def read(self, page, box, task, kind, em=None, *, advisory=False):
        self.remaining -= 1
        record = dict(
            page=page.number + 1, box=rounded(box), kind=kind, task=task, accepted=False
        )
        self.logs.append(record)
        try:
            if self.model is None:
                self.model = LocalVL()
            result = self.model.read(
                region_image(page, box, em), task, limit=24 if advisory else 124
            )
        except Exception as exc:
            if advisory:
                # Optional evidence must not disable the primary recognizer
                # or discard an existing session used by later pages.
                self._advisory_failed = True
            else:
                self.failed = True
                self.model = None
            record.update(reason="vl_unavailable", error=type(exc).__name__)
            return None, record
        record.update(result)
        if not result["complete"] or not result["text"] or "\ufffd" in result["text"]:
            record["reason"] = "vl_incomplete"
            return None, record
        record["reason"] = "vl_conflict"
        return result["text"], record

    def inline_opinion(self, page, box):
        """Spend only unused slots after apply(), one per page, two per file."""
        if (
            self.failed
            or self._advisory_failed
            or self.remaining <= 0
            or len(self._advisory_pages) >= 2
            or page.number in self._advisory_pages
        ):
            return
        self._advisory_pages.add(page.number)
        return self.read(page, box, "formula", "inline_token", advisory=True)

    def divisions(self, page, spans, models, blocked):
        for s in spans:
            if self.failed or not self.remaining:
                return
            candidate = division_candidate(s)
            if not candidate:
                continue
            label, body, b = candidate
            guard = expand(b, b.height, 2 * MARGIN)
            if any(guard.intersects(fitz.Rect(v)) for v in blocked) or any(
                v is not s and overlap(v["box"], guard) > 0.1 for v in spans
            ):
                continue
            if not line_region(page, b) or len(divided(page, b)) != 1:
                continue
            reads = []
            if label:
                # The uncovered strip must itself contain only the number.
                number = fitz.Rect(b.x0, b.y0, s["box"][0], b.y1)
                if not 0.6 * b.height < number.width < 2.5 * b.height:
                    continue
                reads = [
                    models.recognize(sample(page, number, margin=0, pixels=px))
                    for px in (LINE_PX, GRID_PX)
                ]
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
            for pixels in (LINE_PX, GRID_PX):
                other = uni.read(
                    sample(page, b, em=s["size"], pixels=pixels), limit=132
                )
                parsed = system_read(other[0], label)
                if parsed and other[1] >= 0.86:
                    break
            else:
                continue
            if parsed != (rows, ""):
                continue
            text, record = self.read(page, b, "formula", "sign", s["size"])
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
            # Choose both views from page geometry only. Keep the same
            # full bounding box for VL regardless of UniRec's prediction.
            em = part["size"]
            # Fix the geometry before decoding. An unreadable region can be
            # resampled on the encoder's native grid without using its text.
            views = ((b, LINE_PX), (part["body_box"], GRID_PX), (b, GRID_PX))
            for rect, pixels in views:
                other = uni.read(sample(page, rect, em=em, pixels=pixels), limit=132)
                if other[1] >= 0.86 and system_read(other[0], label):
                    break
            else:
                continue
            text, record = self.read(page, b, "formula", "system", em)
            if not text:
                continue
            record["stage"] = (
                "system_agreement" if system_read(text, label) else "system_parse"
            )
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
                or s.get("method") not in (None, "rec6")
                or s.get("vertical")
            ):
                continue
            b = fitz.Rect(s["box"])
            raw = s["text"]
            flagged_line = tuple(s["box"]) in flagged
            if not (flagged_line or "÷" in raw):
                continue
            if not line_region(page, b) or not re.search("[a-zA-Z]", raw):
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
            guard = expand(b, b.height, 2 * MARGIN)
            if any(guard.intersects(fitz.Rect(v)) for v in blocked) or any(
                v is not s and v is not label and overlap(v["box"], guard) > 0.1
                for v in spans
            ):
                continue
            mixed = prose(raw)
            text, record = self.read(
                page,
                b,
                "ocr" if mixed else "formula",
                "mixed" if mixed else "expression",
            )
            if not text:
                continue
            parts = line_parts(text)
            record["stage"] = "parse" if not parts else "segmentation"
            if (
                not parts
                or (mixed and len(parts) < 2)
                or (not mixed and (len(parts) != 1 or not parts[0].get("expr")))
            ):
                continue
            record["stage"] = "numbering"
            if label and (LABEL.match(flatten(parts)) or not parts[0].get("expr")):
                continue
            if not label and not LABEL.match(flatten(parts)):
                continue
            proof = []
            if mixed or "÷" not in flatten(parts):
                for margin in (MARGIN, 2 * MARGIN):
                    t, q = uni.read(sample(page, b, margin=margin))
                    proof.append((line_parts(t), q))
                    if (
                        proof[-1][0]
                        and q >= 0.85
                        and flatten(proof[-1][0]) == flatten(parts)
                    ):
                        break
            record["stage"] = "line_evidence"
            verified = line_proof(page, b, raw, parts, models, proof)
            if verified:
                parts = source_connectors(raw, parts)
                if not parts:
                    record["stage"] = "connectors"
                    continue
                record["stage"] = "whole_line"
            elif mixed and not label and any(other and q >= 0.85 for other, q in proof):
                # Keep conflicting neighbours untouched. Neither OCR confidence
                # nor a repeated decode alone can authorize a new exponent.
                record["stage"] = "segment_evidence"
                readings = [
                    models.recognize_positions(sample(page, b, margin=0, pixels=pixels))
                    for pixels in (GRID_PX, DETAIL_PX)
                ]
                components = ink(page, b, b.height)
                segments = verified_segments(raw, parts, proof, readings, components, b)
                if not segments:
                    continue
                parts = segments
                verified = dict(scope="segments", rec6=readings)
                record["stage"] = "segments"
            else:
                continue
            initial = [s.copy()]
            if label:
                initial.insert(0, label)
                prefix = linear(label["text"])
                parts[0]["text"] = prefix + parts[0]["text"]
                parts[0]["expr"] = prefix + parts[0]["expr"]
                b |= fitz.Rect(label["box"])
                spans.remove(label)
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
        blocked = protected(layout)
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
                    stage=note.get("stage", note["kind"]),
                )
            )

    def summary(self):
        return dict(
            calls=len(self.logs),
            accepted=sum(r["accepted"] for r in self.logs),
            init_s=getattr(self.model, "init_s", 0),
            recognition_s=round(sum(r.get("seconds", 0) for r in self.logs), 3),
            failed=self.failed,
            regions=self.logs,
        )


def align_partners(spans, objects=()):
    """Pair unique, unobstructed neighbors in a *single* planned column."""

    def number(s):
        if (
            s["source"] != "ocr"
            or s.get("vertical")
            or not (s.get("expr") or s.get("parts"))
        ):
            return None
        m = LABEL.match(linear(s["text"]))
        return int(m[0][1:-1]) if m else None

    def neighbors(s):
        n = number(s)
        if not n:
            return []
        b = fitz.Rect(s["box"])
        hits = []
        for v in spans:
            m = number(v)
            if not m or abs(m - n) != 1:
                continue
            c = fitz.Rect(v["box"])
            left, right = (b, c) if n < m else (c, b)
            unit = min(s["size"], v["size"])
            if right.x0 - left.x1 <= unit or abs((b.y0 + b.y1) - (c.y0 + c.y1)) >= unit:
                continue
            # Do not consume fragments separated by a note, table or drawing.
            gap = fitz.Rect(left.x1, min(b.y0, c.y0), right.x0, max(b.y1, c.y1))
            if any(
                gap.intersects(fitz.Rect(o["box"]))
                for o in (*spans, *objects)
                if o is not s and o is not v
            ):
                continue
            hits.append(v)
        return hits

    for s in spans:
        if "exercise_row" in s or not any(
            isinstance(v, dict) and v.get("model") == "paddle_vl"
            for v in s.get("math_evidence", [])
        ):
            continue
        peers = neighbors(s)
        if len(peers) != 1:
            continue
        partner = peers[0]
        if len(neighbors(partner)) != 1:
            continue
        if "exercise_row" in partner:
            if any(
                o is not partner and o.get("exercise_row") == partner["exercise_row"]
                for o in spans
            ):
                continue
        else:
            partner["exercise_row"] = 1 + max(
                (v.get("exercise_row", -1) for v in spans), default=-1
            )
        s["exercise_row"] = partner["exercise_row"]

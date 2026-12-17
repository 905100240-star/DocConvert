"""Region-level text checks for scanned documents."""

import re
import unicodedata
from difflib import SequenceMatcher

import cv2

from .evidence import corroborable_change, line_agreement
from .inference import raster
from .parse import inside


def compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def choose_line(original, candidate, score, *, page=None, corroborated=False):
    a, b = compact(original["text"]), compact(candidate)
    if a == b or not b or "#" in b or "\ufffd" in b:
        return False
    if score < 0.92 or score < original["confidence"] - 0.005:
        return False
    if not (
        corroborated and corroborable_change(original["text"], candidate)
    ) and not line_agreement(
        original["text"], candidate, score, page, original.get("box")
    ):
        return False
    # A high score for a whole line does not justify dropping a word,
    # negative particle, currency symbol or other lexical character.
    if len(b) < len(a) or sum(c.isalpha() for c in b) < sum(c.isalpha() for c in a):
        return False
    if any(a.count(c) > b.count(c) for c in "%+÷×=<>㎡²³"):
        return False
    if len(a) < 5:
        return (
            len(a) == len(b)
            and score > 0.975
            and score > original["confidence"] + 0.025
        )
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.78


def text_pass(page, layout, spans, models, issues=None):
    table_boxes = [d["box"] for d in layout if d["type"] == "table"]
    for s in spans:
        if s["source"] != "ocr" or s.get("vertical") or s.get("expr"):
            continue
        a, b, c, e = s["box"]
        if e <= b or not 1 <= (c - a) / (e - b) <= 45:
            continue
        if len(s["text"]) < 3 or not any(
            c.isalpha() and not c.isascii() for c in s["text"]
        ):
            continue
        if any(inside(s, r) for r in table_boxes):
            continue
        if s["confidence"] >= 0.995 and len(s["text"]) < 18:
            continue
        value, score = models.recognize(raster(page, s["box"]))
        proof = line_agreement(s["text"], value, score, page, s["box"])
        reread = False
        if (
            not proof
            and score > max(0.98, s["confidence"])
            and corroborable_change(s["text"], value)
        ):
            # Same recognizer, different scale and margins. This is a
            # stability test, not independent evidence about changed digits.
            h = e - b
            crop = [a - 0.1 * h, b - 0.1 * h, c + 0.1 * h, e + 0.1 * h]
            views = [
                models.recognize(raster(page, crop, pixels / h)) for pixels in (48, 64)
            ]
            reread = all(t == value and q >= 0.97 for t, q in views)
            if reread:
                proof = "repeated_structure"
                s["repeat_scores"] = [q for _, q in views]
        if choose_line(s, value, score, page=page, corroborated=reread):
            s["before_rec6"] = [s["text"], s["confidence"]]
            s["text_evidence"] = proof
            s.update(text=value, confidence=score, method="rec6")
        elif (
            issues is not None
            and score >= max(0.92, s["confidence"])
            and value
            and compact(value) != compact(s["text"])
            and not proof
        ):
            s["rejected_reading"] = {
                "text": value,
                "score": score,
                "reason": "semantic_conflict",
            }
            issues.append(
                dict(code="text_conflict", page=page.number + 1, box=s["box"])
            )


def signed_decimals(page, spans, models, issues):
    """Review a signed literal after a prompt. Require OCR and math recognition to agree."""
    for s in spans:
        if s.get("expr") or s["source"] != "ocr" or s.get("vertical"):
            continue
        # Consider a signed literal separated from running text, independent of
        # language and prompt punctuation. Bare IDs or embedded operators do not qualify.
        suffix = re.search(r"(?<![\w.+−-])([-−+]\d{2,})\s*$", s["text"])
        if not suffix or not any(c.isalpha() for c in s["text"][: suffix.start()]):
            continue
        value = suffix[1].replace("−", "-")
        x, y, u, v = s["box"]
        h = v - y
        if h <= 0 or u - x <= h * (len(value) * 0.65 + 1):
            continue
        region = [u - h * 0.65 * len(value), y - h * 0.08, u + h * 0.08, v + h * 0.08]
        candidates = []
        for px in (40, 48, 56, 64):
            text, score = models.recognize(raster(page, region, px / h))
            t = compact(text).replace("−", "-")
            if t and unicodedata.category(t[0]) == "Po":
                t = t[1:]
            if (
                score > max(0.89, s.get("confidence", 0.0))
                and re.fullmatch(r"[-+]\d+\.\d+", t)
                and t.replace(".", "") == value
            ):
                candidates.append(t)
        if len(candidates) < 3 or len(set(candidates)) != 1:
            continue
        image = raster(page, [u - h * 0.55 * len(value), y, u, v], 64 / h)
        for pad in (4, 10):
            img = cv2.copyMakeBorder(
                image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
            tex, score = models.formula(img)
            if (
                score < 0.93
                or score <= s.get("confidence", 0.0)
                or "".join(tex.split()).replace("−", "-") != candidates[0]
            ):
                break
        else:
            s.update(
                initial=[dict(s)],
                method="signed_decimal",
                text=s["text"][: suffix.start(1)]
                + candidates[0]
                + s["text"][suffix.end(1) :],
            )
            issues.append(
                dict(code="decimal_review", page=page.number + 1, box=s["box"])
            )


def scan_columns(layout, w, h):
    """Proposal from repeated whitespace, independent of OCR tiling or paper size.

    Only continuous gutters qualify. The planner checks spanning objects and
    falls back to local bands when the page cannot have a single partition.
    """
    from statistics import median

    lines = sorted(
        (
            d["box"]
            for d in layout
            if d["type"] == "text"
            and d["box"][2] > d["box"][0]
            and d["box"][3] > d["box"][1]
        )
    )
    if not lines or min(w, h) <= 0:
        return
    groups = []
    right = None
    for box in lines:
        if right is None or box[0] > right:
            groups.append([])
        groups[-1].append(box)
        right = max(right or 0, box[2])
    if len(groups) < 2 or any(len(row) < 3 for row in groups):
        return
    ranges = [
        (
            min(b[0] for b in group),
            min(b[1] for b in group),
            max(b[2] for b in group),
            max(b[3] for b in group),
        )
        for group in groups
    ]
    em = median(min(b[3] - b[1], b[2] - b[0]) for b in lines)
    cuts = []
    for (x, y, u, v), (a, b, c, d) in zip(ranges, ranges[1:]):
        gap = a - u
        # Mid-word breaks and isolated labels do not define columns.
        if (
            gap < min(em * 0.5, w * 0.012)
            or gap > min(u - x, c - a) * 0.65
            or min(v, d) - max(y, b) < 0.5 * max(v - y, d - b)
            or min(v - y, d - b) < h * 0.25
        ):
            return
        cuts.append((a + u) / 2)
    return [[h, cuts + [w]]]

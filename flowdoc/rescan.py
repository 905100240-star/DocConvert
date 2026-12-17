"""Region-level text checks for scanned documents."""

import re
import unicodedata
from difflib import SequenceMatcher

import cv2

from .inference import raster
from .parse import inside


def compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def choose_line(original, candidate, score):
    a, b = compact(original["text"]), compact(candidate)
    if a == b or not b or "#" in b or "\ufffd" in b:
        return False
    if score < 0.92 or score < original["confidence"] - 0.005:
        return False
    if re.findall(r"[0-9]+(?:\.[0-9]+)?", a) != re.findall(r"[0-9]+(?:\.[0-9]+)?", b):
        return False
    if len(b) < len(a) and not (
        len(b) == len(a) - 1 and score > original["confidence"] + 0.01
    ):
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


def text_pass(page, layout, spans, models):
    table_boxes = [d["box"] for d in layout if d["type"] == "table"]
    for s in spans:
        if s["source"] != "ocr" or s.get("vertical") or s.get("expr"):
            continue
        a, b, c, e = s["box"]
        if c - a < 12 or e - b < 3 or c - a > 45 * (e - b):
            continue
        if len(s["text"]) < 3 or not re.search("[一-鿿]", s["text"]):
            continue
        if any(inside(s, r) for r in table_boxes):
            continue
        if s["confidence"] >= 0.995 and len(s["text"]) < 18:
            continue
        value, score = models.recognize(raster(page, s["box"]))
        if choose_line(s, value, score):
            s["before_rec6"] = [s["text"], s["confidence"]]
            s.update(text=value, confidence=score, method="rec6")


def signed_decimals(page, spans, models, issues):
    """Review a signed literal after a prompt. Require OCR and math recognition to agree."""
    for s in spans:
        if s.get("expr") or s["source"] != "ocr" or s.get("vertical"):
            continue
        suffix = re.search(r"[:：]\s*([-−+]\d{2,3})$", s["text"])
        if not suffix or not re.search("[一-鿿]", s["text"]):
            continue
        value = suffix[1].replace("−", "-")
        x, y, u, v = s["box"]
        h = v - y
        if u - x < 4 * h or h < 5:
            continue
        region = [u - h * 0.635 * len(value), y - h * 0.07, u + h * 0.06, v + h * 0.07]
        candidates = []
        for z in (4, 5, 6, 7):
            text, score = models.recognize(raster(page, region, z))
            t = compact(text).lstrip(":").replace("−", "-")
            if (
                score > 0.89
                and re.fullmatch(r"[-+]\d+\.\d+", t)
                and t.replace(".", "") == value
            ):
                candidates.append(t)
        if len(candidates) < 3 or len(set(candidates)) != 1:
            continue
        image = raster(page, [u - h * 0.535 * len(value), y, u, v], 7)
        for pad in (4, 10):
            img = cv2.copyMakeBorder(
                image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3
            )
            tex, score = models.formula(img)
            if (
                score < 0.93
                or re.sub(r"[\s^{}]", "", tex).replace("−", "-") != candidates[0]
            ):
                break
        else:
            s.update(
                initial=[dict(s)],
                method="signed_decimal",
                text=s["text"][: suffix.start(1)] + candidates[0],
            )
            issues.append(
                dict(code="decimal_review", page=page.number + 1, box=s["box"])
            )


def scan_columns(layout, w, h):
    """Find repeated column gutters in a three-up scan, ignoring the side strips."""
    if w < 1.2 * h:
        return
    lines = [
        d["box"]
        for d in layout
        if d["type"] == "text" and d["box"][2] - d["box"][0] > w * 0.105
    ]
    if len(lines) < 9:
        return
    pivots = []
    for i in (1, 2):
        middle = w * i / 3

        def rank(x):
            return (sum(1 for a, _, b, _ in lines if a < x < b), abs(x - middle))

        x = min(range(round(middle - w * 0.105), round(middle + w * 0.105)), key=rank)
        if rank(x)[0] > len(lines) * 0.08:
            return
        a = max((b[2] for b in lines if b[2] <= x), default=0)
        b = min((b[0] for b in lines if b[0] >= x), default=w)
        if b - a < 5 or b - a > w * 0.14:
            return
        pivots.append((a + b) / 2)
    if (
        min(
            sum(a < (b[0] + b[2]) / 2 < c for b in lines)
            for a, c in zip([0] + pivots, pivots + [w])
        )
        < 3
    ):
        return
    return [[h, pivots + [w]]]

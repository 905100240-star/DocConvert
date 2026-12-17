"""Source-preserving checks shared by OCR prose and table cells."""

import unicodedata as ud

import cv2
import numpy as np

from .inference import raster


def tokens(value):
    """Read semantic glyphs before compatibility folding destroys script position."""
    raw = "".join(ud.normalize("NFC", value).split())
    for i, c in enumerate(raw):
        family = ud.category(c)
        decomposed = ud.decomposition(c)
        if decomposed.startswith(("<super>", "<sub>", "<square>")):
            yield c
            continue
        if decomposed.startswith("<wide>"):
            c = ud.normalize("NFKC", c)
        # A leading decimal or a separator inside a time/ratio also changes
        # the value. Normalize width only, never punctuation identity.
        if (c in ".,٫٬" and i + 1 < len(raw) and raw[i + 1].isdigit()) or (
            c in ":：'’"
            and i
            and i + 1 < len(raw)
            and raw[i - 1].isdigit()
            and raw[i + 1].isdigit()
        ):
            yield c
        elif family == "Pd" or c == "−":
            yield "-" if c in "-−﹣" else c
        elif (
            c.isnumeric()
            or family in ("Sm", "Sc")
            or c in "%‰‱°×÷±·/()[]{}"
            or c.isalpha()
            and (c.isascii() or c.lower() != c.upper())
        ):
            yield c


def preserves_values(old, new, *, scripts=False):
    left, right = list(tokens(old)), list(tokens(new))
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        # An already present script cannot be flattened, moved between
        # sub/superscript or exchanged for a different digit.
        if not (
            scripts
            and a.isdecimal()
            and ud.decomposition(b).startswith(("<super>", "<sub>"))
            and ud.normalize("NFKC", b) == a
        ):
            return False
    return True


def printed_equal(page, box, at_end):
    """Check the actual pair of bars at a line edge; reject borders and single dashes."""
    x, y, u, v = box
    h = v - y
    if h <= 0:
        return False
    edge = u if at_end else x
    clip = [
        edge - h * (1.4 if at_end else 0.5),
        y,
        edge + h * (0.5 if at_end else 1.4),
        v,
    ]
    gray = cv2.cvtColor(raster(page, clip, 64 / h), cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    H, _ = mask.shape
    # Measure in the original line coordinates, not from a padded crop edge.
    anchor = (edge - max(clip[0], page.rect.x0)) * 64 / h
    bars = []
    for a, b, w, d, _ in cv2.connectedComponentsWithStats(np.uint8(mask))[2][1:]:
        if (
            w >= 4 * d
            and 0.32 * H < w < 1.35 * H
            and 0.15 * H < b + d / 2 < 0.85 * H
            and max(a - anchor, anchor - a - w, 0) <= 0.5 * H
            and (a < anchor if at_end else a + w > anchor)
        ):
            bars.append((a + w / 2, b + d / 2, w))
    if len(bars) != 2:
        return False
    (x, y, w), (a, b, u) = bars
    return (
        abs(x - a) < 0.15 * min(w, u)
        and min(w, u) > 0.7 * max(w, u)
        and 0.07 * H < abs(y - b) < 0.42 * H
    )


def corroborable_change(old, new):
    """A second view can support omissions, never rewrite signed values.

    Repeated operator prefixes must be the only additions, each immediately
    before a separate identifier. Also allow one isolated letter-number
    reading in a prose script without decimal or alphabetic case changes.
    """
    a, b = (ud.normalize("NFC", text) for text in (old, new))
    if len(a) == len(b):
        changes = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(changes) != 1:
            return False
        i = changes[0]
        if not (
            ud.category(a[i]) == ud.category(b[i]) == "Lo"
            and b[i].isnumeric()
            and not a[i].isnumeric()
        ):
            return False
        # Only an isolated logographic numeral, never a digit sequence or a unit.
        return 0 < i < len(a) - 1 and all(
            ud.category(c) == "Lo" and not c.isnumeric() for c in (a[i - 1], a[i + 1])
        )
    additions = []
    j = 0
    for i, c in enumerate(b):
        if j < len(a) and a[j] == c:
            j += 1
            continue
        if not (
            ud.category(c) == "Sm"
            and ud.bidirectional(c) == "ON"
            and (not j or not a[j - 1].isalnum())
            and j < len(a)
            and a[j].isalpha()
            and a[j].lower() != a[j].upper()
        ):
            return False
        additions.append(c)
    return j == len(a) and len(additions) >= 2 and len(set(additions)) == 1


def line_agreement(old, new, score, page=None, box=None):
    """Return the evidence supporting a change, or None for unresolved disagreement."""
    if preserves_values(old, new):
        return "same_values"
    if score < 0.98 or page is None or not box:
        return
    # One ambiguous punctuation glyph at a boundary may be reclassified
    # when independent strokes support the new reading. Never override an
    # existing sign, digit, letter, or parenthesis.
    a, b = old.strip(), new.strip()
    if not a or not b:
        return
    for end in (True, False):
        i = -1 if end else 0
        if b[i] != "=" or ud.category(a[i]) != "Po" or list(tokens(a[i])):
            continue
        before, after = (a[:-1], b[:-1]) if end else (a[1:], b[1:])
        if preserves_values(before, after, scripts=True) and printed_equal(
            page, box, end
        ):
            return "printed_relation"


def observe(spans):
    """Snapshot extracted span content before in-place correction and merging."""
    return {
        s["id"]: dict(
            text=s["text"],
            box=list(s["box"]),
            source=s["source"],
            **({"confidence": s["confidence"]} if "confidence" in s else {}),
            **({"expr": s["expr"]} if s.get("expr") else {}),
        )
        for s in spans
    }


def checkpoint(records, phase, spans):
    """Keep a compact, replayable account, including source removals."""
    now = observe(spans)
    prior = records["current"]
    changed = {sid: row for sid, row in now.items() if row != prior.get(sid)}
    removed = sorted(prior.keys() - now.keys())
    if changed or removed:
        records["changes"].append(dict(phase=phase, updated=changed, removed=removed))
    records["current"] = now

"""Bridge an unowned horizontal line inside an otherwise detected paragraph."""

import unicodedata as ud

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import overlap, rounded


def paragraph_neighbors(box, spans, paragraphs):
    """Find a unique pair of pre-existing lines with comparable local spacing.

    Their x extents must independently cover this line, so the region cannot
    straddle columns. Do not chain rescued lines to justify further additions.
    """
    covering = [p for p in paragraphs if overlap(box, p) > 0.9]
    if len(covering) != 1:
        return
    sides = [[], []]
    for s in spans:
        if (
            s.get("source") != "ocr"
            or s.get("vertical")
            or s.get("expr")
            or s.get("parts")
        ):
            continue
        if s.get("confidence", 0) < 0.9 or s.get("method") in (
            "det6_line",
            "det6_bridge",
            "uncovered_line",
        ):
            continue
        if (
            sum(c.isalpha() for c in s["text"]) < 4
            or overlap(s["box"], covering[0]) < 0.8
        ):
            continue
        row = fitz.Rect(s["box"])
        if row.is_empty or not 2 / 3 <= row.height / box.height <= 1.5:
            continue
        em = (row.height + box.height) / 2
        common = min(row.x1, box.x1) - max(row.x0, box.x0)
        if (
            common < 0.8 * box.width
            or min(abs(row.x0 - box.x0), abs(row.x1 - box.x1)) > em
        ):
            continue
        dy = ((row.y0 + row.y1) - (box.y0 + box.y1)) / 2
        if em <= abs(dy) <= 3 * em:
            sides[int(dy > 0)].append((abs(dy), s["id"]))
    if not all(sides):
        return
    above, below = map(sorted, sides)
    if any(
        len(side) > 1 and side[1][0] - side[0][0] < box.height / 2
        for side in (above, below)
    ):
        return
    if abs(above[0][0] - below[0][0]) > box.height / 2:
        return
    return above[0][1], below[0][1]


def line_ink(rgb):
    """Reject rules, empty boxes, multi-row crops and large internal gutters."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = mask.shape
    if not 0.05 <= mask.mean() <= 0.5 or mask.mean(axis=1).max() > 0.8:
        return False
    y = np.flatnonzero(mask.any(axis=1))
    x = np.flatnonzero(mask.any(axis=0))
    if y.size < max(2, h / 3) or x.size < max(2, w / 3):
        return False
    if np.diff(y).max() > h / 4 or np.diff(x).max() > h:
        return False
    # An internal horizontal gap separating two substantial strips of ink
    # suggests two rows. Ignore small detached accents at the top and bottom.
    mass = np.cumsum(mask.sum(axis=1)) / mask.sum()
    if any(0.20 < mass[y[k]] < 0.80 for k in np.flatnonzero(np.diff(y) > h / 10)):
        return False
    return bool(x[0] <= h and w - 1 - x[-1] <= h)


def prose(reads):
    """Preserve case, word boundaries and script distinctions in both views."""
    words = [ud.normalize("NFC", s.strip()) for s, q in reads]
    if len(words) < 2 or len(set(words)) != 1 or min(q for s, q in reads) < 0.95:
        return False
    text = words[0]
    if sum(c.isalpha() for c in text) < 4 or not all(
        token and any(c.isalpha() for c in token) for token in text.split()
    ):
        return False
    # This fallback does not arbitrate formulae, enumerations or amounts.
    return all(
        not c.isnumeric()
        and (
            ud.category(c)[0] in ("L", "M")
            or ud.category(c) in {"Zs", "Pd", "Pf", "Pi", "Po"}
        )
        for c in text
    )


def bridge(page, spans, layout, models, issues, regions, blocked, attempted, budget):
    """Extra language-independent evidence path for missed paragraph rows."""
    paragraphs = [
        d["box"]
        for d in layout
        if d["type"] in ("text", "abstract", "reference_content") and d["score"] >= 0.75
    ]
    if not paragraphs or budget <= 0:
        return
    owners = np.array([s["box"] for s in spans] + blocked, dtype=float).reshape(-1, 4)
    # The recognition graph normalizes to height 48 and caps width at 2400.
    for i, box in enumerate(regions):
        if budget <= 0:
            break
        if (
            box.is_empty
            or not page.rect.contains(box)
            or not 4 <= box.width / box.height < 2400 / 48
        ):
            continue
        previous = attempted.get(i, [])
        if previous is None or (previous and not prose(previous)):
            continue
        gap = box.height / 8
        expanded = (box + (-gap, -gap, gap, gap)) & page.rect
        if np.any(
            (owners[:, 0] < expanded.x1)
            & (owners[:, 2] > expanded.x0)
            & (owners[:, 1] < expanded.y1)
            & (owners[:, 3] > expanded.y0)
        ):
            continue
        peers = paragraph_neighbors(box, spans, paragraphs)
        if not peers:
            continue
        budget -= 1
        crop = raster(page, box, 48 / box.height)
        if not line_ink(crop):
            continue
        reads = [
            models.recognize(crop),
            models.recognize(raster(page, expanded, 64 / box.height)),
        ]
        if not prose(previous + reads):
            issues.append(
                {
                    "page": page.number + 1,
                    "code": "coverage_uncertain",
                    "box": rounded(box),
                    "reason": "paragraph_disagreement",
                }
            )
            continue
        text = reads[0][0].strip()
        # Bound the proposed character count by a normal text advance,
        # measured in units of this crop's height rather than PDF points.
        n = sum(ud.category(c)[0] == "L" for c in text)
        if not 0.5 <= n * box.height / box.width <= 4:
            continue
        spans.append(
            {
                "id": f"{page.number + 1}:bridge.{i}",
                "source": "ocr",
                "text": text,
                "box": rounded(box),
                "size": round(0.84 * box.height, 2),
                "y": round(box.y1 - 0.14 * box.height, 2),
                "vertical": False,
                "confidence": min(q for t, q in previous + reads),
                "method": "det6_bridge",
                "readings": previous + reads,
                "neighbor_ids": list(peers),
            }
        )
        owners = np.vstack((owners, rounded(box)))
        issues[:] = [
            v
            for v in issues
            if not (
                v.get("page") == page.number + 1
                and v.get("code") == "coverage_uncertain"
                and v.get("box") == rounded(box)
                and v.get("detector") == "det6"
                and not v.get("reason")
            )
        ]
        issues.append(
            {
                "page": page.number + 1,
                "code": "recovered_line",
                "box": rounded(box),
                "detector": "det6",
                "support": "paragraph",
            }
        )

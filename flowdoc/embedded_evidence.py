"""Resolve a small text region strictly through an unchanged original OCR child.

A contained prefix or suffix is evidence only for its own box. It says nothing
about recognition of the rest of its parent. No glyphs or ownership are changed.
"""

import unicodedata

from .parse import overlap


def _intersects(items, rect):
    return [s for s in items if s.get("box") and overlap(s["box"], rect) > 0]


def _visible(text):
    return (
        text
        and text.strip()
        and "\ufffd" not in text
        and not any(unicodedata.category(c).startswith("C") for c in text)
    )


def embedded_evidence(pg, rect, owned):
    """Only call for an unassigned text proposal after the normal centre test."""
    extracted = pg.get("evidence", {}).get("extracted", {})
    if not extracted:
        return None
    original = [
        (key, s)
        for key, s in extracted.items()
        if s.get("box") and overlap(s["box"], rect) > 0
    ]
    if len(original) != 1:
        return None
    key, child = original[0]
    area = child["box"]
    token = child.get("text")
    # The same relative coverage criterion as for the other object owners,
    # required here in both directions. A prefix of an original line cannot
    # explain a larger proposal containing missing words or adjacent figures.
    if (
        child.get("source") != "ocr"
        or child.get("confidence", 0) < 0.90
        or child.get("vertical")
        or child.get("rejected_reading")
        or not _visible(token)
        or min(overlap(area, rect), overlap(rect, area)) <= 0.7
    ):
        return None

    # Require an unambiguous owner even among non-text source objects. The
    # caller already filtered graphic members out of the allowed owner list.
    matches = _intersects(pg.get("source", ()), rect)
    if len(matches) != 1:
        return None
    parent = matches[0]
    box = parent["box"]
    value = parent.get("text")
    if (
        parent not in owned
        or parent.get("vertical")
        or parent.get("rejected_reading")
        or parent.get("source") != "ocr"
        or not _visible(value)
        or not parent.get("id")
        or value == token
        or value.find(token) < 0
        or value.find(token) != value.rfind(token)
        or min(overlap(area, box), overlap(rect, box)) <= 0.7
    ):
        return None

    if value.startswith(token):
        edge = "start"
    elif value.endswith(token):
        edge = "end"
    else:
        return None
    # Follow only intact, uniquely located children. Reject single-box
    # substitutions, visual ambiguity, and text-only evidence without boxes.
    initial = parent.get("initial") or []
    if len(initial) < 2 or not all(
        isinstance(c, dict) and c.get("box") and c.get("id") for c in initial
    ):
        return None
    descendants = _intersects(initial, rect)
    if len(descendants) != 1:
        return None
    leaf = descendants[0]
    if (
        leaf.get("id") != key
        or leaf.get("source") != "ocr"
        or leaf.get("vertical")
        or leaf.get("rejected_reading")
        or leaf.get("text") != token
        or list(leaf["box"]) != list(area)
        or leaf.get("confidence", 0) < 0.90
    ):
        return None
    rest = [c for c in initial if c is not leaf]
    if any(c["id"] == key or c.get("vertical") for c in rest):
        return None
    if edge == "start" and any(c["box"][0] < area[2] for c in rest):
        return None
    if edge == "end" and any(c["box"][2] > area[0] for c in rest):
        return None
    return {
        "child_id": key,
        "owner_id": parent["id"],
        "edge": edge,
        "child_coverage": round(overlap(area, rect), 3),
        "region_coverage": round(overlap(rect, area), 3),
    }

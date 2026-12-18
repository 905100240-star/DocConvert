"""Locate unexplained source evidence inside otherwise accounted-for regions."""

import cv2
import numpy as np
import pymupdf as fitz

from .evidence import preserves_values
from .parse import overlap, rounded


def cell_residuals(gray, scale, table, sources, detections):
    """Seek independent line detections with actual ink unclaimed by a cell.

    A detected object must be inside one logical cell. Remove source text
    and long rules before testing ink. Never infer a value from its column.
    """
    cells = [c for c in table["cells"] if c.get("box")]
    if not cells:
        return
    tbox = fitz.Rect(table["box"])
    for region in detections:
        area = fitz.Rect(region)
        if area.is_empty or not tbox.intersects(area):
            continue
        matches = [c for c in cells if overlap(area, c["box"]) > 0.9]
        if len(matches) != 1:
            continue
        cell = matches[0]
        ids = cell.get("ids", [])
        # Unknown ownership and opaque replacement cells need a separate path.
        if any(k not in sources for k in ids) or (cell.get("text") and not ids):
            continue
        box = fitz.Rect(cell["box"])
        if area.height > box.height or area.width < area.height / 3:
            continue
        clip = area & box
        rect = (clip * fitz.Matrix(scale, scale)).irect & fitz.IRect(
            0, 0, gray.shape[1], gray.shape[0]
        )
        if min(rect.width, rect.height) < 4:
            continue
        tile = gray[rect.y0 : rect.y1, rect.x0 : rect.x1]
        # Require paper/ink contrast, independent of the background brightness.
        if float(np.ptp(tile)) < 255 / 6:
            continue
        _, ink = cv2.threshold(tile, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if ink.mean() > 0.5:
            continue
        for sid in ids:
            text = fitz.Rect(sources[sid]["box"])
            margin = min(text.height, area.height) / 8
            cover = (
                (text + (-margin, -margin, margin, margin)) * fitz.Matrix(scale, scale)
            ).irect & rect
            if not cover.is_empty:
                ink[
                    cover.y0 - rect.y0 : cover.y1 - rect.y0,
                    cover.x0 - rect.x0 : cover.x1 - rect.x0,
                ] = 0
        ink[ink.mean(axis=1) > 0.9, :] = 0
        ink[:, ink.mean(axis=0) > 0.9] = 0
        ys, xs = np.nonzero(ink)
        if not len(xs):
            continue
        h = rect.height
        if np.ptp(ys) < h / 3 or np.ptp(xs) < h / 4 or len(xs) < h * h / 16:
            continue
        yield {
            "reason": "unread_cell_ink",
            "row": cell["r"],
            "column": cell["c"],
            "box": rounded(clip),
            "pixels": len(xs),
        }


def inspect_inside(pg, blocks, issues, owners, gray, scale, detections):
    """Keep source coverage separate from XML fidelity and count by location."""
    evidence = pg.get("evidence", {})
    conflicts = []
    for r in evidence.get("inline_tokens", {}).get("review", []):
        conflicts.append(
            {"reason": "inline_conflict", "detail": r["reason"], "box": r["box"]}
        )
    sources = {s["id"]: s for s in pg["source"]}
    for s in sources.values():
        other = s.get("rejected_reading")
        if (
            other
            and owners.get(s["id"]) == "p"
            and not preserves_values(
                s["text"].replace("℃", "°C").replace("℉", "°F"),
                other["text"].replace("℃", "°C").replace("℉", "°F"),
                scripts=True,
            )
        ):
            conflicts.append(
                {"reason": "value_conflict", "id": s["id"], "box": s["box"]}
            )
    for issue in issues:
        if issue.get("page") == pg["number"] and issue["code"] == "cell_value_review":
            conflicts.append(
                dict(
                    reason="cell_value_review",
                    detail=issue.get("reason"),
                    **{k: issue[k] for k in ("row", "column", "box") if k in issue},
                )
            )
    if pg.get("scan") and detections:
        for b in blocks:
            if b["kind"] == "table":
                conflicts.extend(cell_residuals(gray, scale, b, sources, detections))
    return conflicts

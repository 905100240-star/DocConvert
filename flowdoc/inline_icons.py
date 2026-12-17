"""Keep small symbols embedded between words in the same editable paragraph."""

import cv2
import numpy as np
import pymupdf as fitz

from .inference import raster
from .parse import rounded, union
from .plan import para


def nearby_ink(page, area, em):
    """Verify an unclaimed companion symbol at the scale of adjacent artwork."""
    area &= page.rect
    if (
        area.width < 0.9 * em
        or area.width > 4 * em
        or area.height > 6 * em
        or area.get_area() > 30000
    ):
        return
    z = 3
    gray = cv2.cvtColor(raster(page, area, z), cv2.COLOR_RGB2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 235))
    boxes = []
    for x, y, w, h, n in stats[1:].tolist():
        if n < z * z * 0.01 * em**2 or max(w, h) < 0.28 * em * z:
            continue
        boxes.append(
            fitz.Rect(
                (int(area.x0 * z) + x) / z,
                (int(area.y0 * z) + y) / z,
                (int(area.x0 * z) + x + w) / z,
                (int(area.y0 * z) + y + h) / z,
            )
        )
    if not 1 <= len(boxes) <= 2:
        return
    r = max(boxes, key=lambda b: b.get_area())
    if not (0.93 * em <= r.height <= 2.44 * em and 0.8 < r.width / r.height < 1.25):
        return
    if any(b is not r and b.width > 0.48 * em for b in boxes):
        return
    # A small adjoining delimiter can be part of the symbol.
    return rounded(
        (fitz.Rect(union([dict(box=list(v)) for v in boxes])) + (-0.5, -0.5, 0.5, 0.5))
        & area
    )


def inline_icons(page, blocks, lookup, em, width):
    pictures = [
        b
        for b in blocks
        if b["kind"] == "figure"
        and not b.get("ids")
        and not b.get("choice")
        and 0.65 * em < fitz.Rect(b["box"]).height < 2.9 * em
        and 0.65 * em < fitz.Rect(b["box"]).width < 3.8 * em
    ]
    if not pictures:
        return
    for b in list(blocks):
        if (
            b["kind"] != "p"
            or b.get("method")
            or b.get("lines") != 1
            or not 2 <= len(b["ids"]) <= 12
        ):
            continue
        if any(r.get("expr") or r.get("underline") for r in b["runs"]):
            continue
        spans = [lookup[i] for i in b["ids"]]
        if any(s.get("method") or s["source"] != "ocr" for s in spans):
            continue
        gaps = {}
        found = {}
        for j, (s, t) in enumerate(zip(spans, spans[1:])):
            x = s["box"][2]
            u = t["box"][0]
            if not 0.69 * em < u - x < 4.2 * em:
                continue
            area = fitz.Rect(x, b["box"][3] - 2.55 * em, u, b["box"][3] + 0.25 * em)
            gaps[j] = area
            for pic in pictures:
                r = fitz.Rect(pic["box"])
                if (
                    r.x0 >= x - 0.22 * em
                    and r.x1 <= u + 0.22 * em
                    and abs(r.y1 - b["box"][3]) < 0.53 * em
                    and 0.68 < r.width / r.height < 1.45
                ):
                    found[j] = pic
        if not found:
            continue
        symbols = {i: p["box"] for i, p in found.items()}
        for j, area in gaps.items():
            if j not in symbols and page is not None:
                extra = nearby_ink(page, area, em)
                if extra and not any(
                    (fitz.Rect(extra) & fitz.Rect(s["box"])).get_area()
                    > 0.05 * fitz.Rect(extra).get_area()
                    for s in lookup.values()
                ):
                    symbols[j] = extra
        runs = []
        group = []
        for i, s in enumerate(spans):
            group.append(s)
            if i in symbols or i == len(spans) - 1:
                runs.extend(para([group], width, group[0]["box"][0], em)["runs"])
                group = []
            if i in symbols:
                runs.append(dict(text="", icon=symbols[i]))

        def plain(rs):
            return "".join("".join(r["text"] for r in rs).split())

        if plain(runs) != plain(b["runs"]):
            continue
        b.update(
            method="inline_icons",
            runs=runs,
            icon_count=len(symbols),
            box=union([b] + [dict(box=s) for s in symbols.values()]),
        )
        for pic in found.values():
            pictures.remove(pic)
            blocks.remove(pic)

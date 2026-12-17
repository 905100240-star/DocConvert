"""Source evidence in unrotated PDF points. No network clients or model downloads."""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pymupdf as fitz

from .table_grid import (
    MAX_COLUMN_EDGES,
    disjoint_grid,
    grid_buckets,
    internal_columns,
    split_band,
)


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def rounded(box):
    return [round(v, 2) for v in box]


def union(items):
    rect = fitz.Rect()
    for s in items:
        rect |= fitz.Rect(s["box"])
    return rounded(rect)


def inside(item, rect):
    a, b, c, d = item["box"]
    return rect[0] <= (a + c) / 2 < rect[2] and rect[1] <= (b + d) / 2 < rect[3]


def overlap(a, b):
    r = fitz.Rect(a)
    return (r & fitz.Rect(b)).get_area() / max(0.001, r.get_area())


def recover_type1(page, data, flags):
    """Use verified glyph names from embedded Type1 encodings, never guess by glyph index."""
    glyphs = dict(
        summation="∑",
        product="∏",
        integral="∫",
        bracketleft="[",
        bracketright="]",
        parenleft="(",
        parenright=")",
        braceleft="{",
        braceright="}",
        radical="√",
    )
    tables = {}
    for xref, _, kind, name, *_ in page.get_fonts():
        if (
            kind != "Type1"
            or not xref
            or page.parent.xref_get_key(xref, "Encoding")[0] != "null"
        ):
            continue
        raw = page.parent.extract_font(xref)[-1][:32768].split(b"eexec")[0]
        for code, token in re.findall(rb"dup\s+(\d+)\s+/([a-zA-Z]+)\s+put", raw):
            label = re.sub(r"(bigg?|display|text)$", "", token.decode().lower())
            if label in glyphs:
                tables.setdefault((name.split("+")[-1], int(code)), set()).add(
                    glyphs[label]
                )
    if not tables:
        return
    alternate = page.get_text(
        "dict", flags=flags | fitz.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    )

    def items(info):
        for b in info["blocks"]:
            for l in b.get("lines", []):
                yield from l["spans"]

    for s, cid in zip(items(data), items(alternate)):
        if s["text"] != "\ufffd" or len(cid["text"]) != 1 or s["bbox"] != cid["bbox"]:
            continue
        values = tables.get((s["font"], ord(cid["text"])), set())
        if len(values) == 1:
            s["text"] = next(iter(values))
            s["recovered"] = True


def get_spans(page):
    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP
    data = page.get_text("dict", flags=flags)
    if any(
        "\ufffd" in s["text"]
        for b in data["blocks"]
        for l in b.get("lines", [])
        for s in l["spans"]
    ):
        recover_type1(page, data, flags)
    out, seen = [], set()
    for bi, block in enumerate(data["blocks"]):
        for li, line in enumerate(block.get("lines", [])):
            for si, s in enumerate(line["spans"]):
                text = re.sub(
                    r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "\ufffd", s["text"]
                )
                if not text.strip():
                    continue
                box = rounded(s["bbox"])
                key = (text, *[round(x, 1) for x in box])
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    dict(
                        id=f"{page.number + 1}:{bi}.{li}.{si}",
                        box=box,
                        y=round(s["origin"][1], 2),
                        text=text,
                        font=s["font"],
                        size=round(s["size"], 2),
                        color=s["color"],
                        bold=bool(s["flags"] & 16),
                        italic=bool(s["flags"] & 2),
                        vertical=abs(line["dir"][1]) > 0.5,
                        source="pdf",
                        recovered=s.get("recovered", False),
                        hidden=s.get("alpha", 255) == 0
                        or ("char_flags" in s and not (s["char_flags"] & 24)),
                    )
                )
    return out


class LocalOCR:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else None
        self.engine = None
        self.second = None

    def read(self, page, clip, evidence_id, retry=False):
        # A single in-process session for all pages. Cache only by exact raster input.
        zoom = min(3 if retry else 4, 3600 / max(clip.width, clip.height))
        px = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        im = np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width, 3)
        prefix = b"v4-alt1500-1|" if retry else b"rapidocr-1.4.4-v4|0.3|"
        key = hashlib.sha256(prefix + str(im.shape).encode() + px.samples).hexdigest()
        cache = self.folder / (key + ".json") if self.folder else None
        if cache and cache.is_file():
            results = json.loads(cache.read_text("utf8"))
        else:
            from rapidocr_onnxruntime import RapidOCR

            if retry and self.second is None:
                self.second = RapidOCR(
                    intra_op_num_threads=4,
                    inter_op_num_threads=1,
                    det_box_thresh=0.32,
                    det_thresh=0.20,
                    det_unclip_ratio=1.5,
                    text_score=0.32,
                    max_side_len=1500,
                )
            if not retry and self.engine is None:
                self.engine = RapidOCR(
                    intra_op_num_threads=4,
                    inter_op_num_threads=1,
                    text_score=0.3,
                    max_side_len=2304,
                )
            engine = self.second if retry else self.engine
            results, _ = engine(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(results, ensure_ascii=False), "utf8")
        out = []
        for j, (points, text, score) in enumerate(results or []):
            pts = np.array(points)
            x, y = (pts.min(0) + [px.x, px.y]) / zoom
            a, b = (pts.max(0) + [px.x, px.y]) / zoom
            h = b - y
            out.append(
                dict(
                    id=f"{page.number + 1}:ocr{evidence_id}.{int(retry)}.{j}",
                    box=rounded((x, y, a, b)),
                    text=text,
                    size=round(min(h * 0.84, 32), 2),
                    y=round(b - 0.14 * h, 2),
                    source="ocr",
                    confidence=round(float(score), 4),
                    vertical=bool(h > 2.2 * (a - x)),
                )
            )
        return out


def paper_scan(page, clip, ocr, issues, fallback=None):
    # Two-up exams: split only across a clear central strip.
    w, h = clip.width, clip.height
    parts = [clip]
    if w > 1.22 * h:
        px = page.get_pixmap(clip=clip, colorspace=fitz.csGRAY)
        ink = (
            np.frombuffer(px.samples, np.uint8).reshape(px.height, px.width) < 175
        ).mean(0)
        window = max(6, int(w * 0.02))
        mid = int(w * 0.5)
        cut = (
            int(
                np.argmin(
                    np.convolve(ink, np.ones(window) / window, mode="same")[
                        mid - window : mid + window
                    ]
                )
            )
            + mid
            - window
        )
        if ink[cut - window // 2 : cut + window // 2].mean() < 0.008:
            parts = [
                fitz.Rect(clip.x0, clip.y0, clip.x0 + cut, clip.y1),
                fitz.Rect(clip.x0 + cut, clip.y0, clip.x1, clip.y1),
            ]
    out = []
    for j, r in enumerate(parts):
        main = ocr.read(page, r, j)
        extra = ocr.read(page, r, j, True)
        for s in extra:
            if s["confidence"] < 0.7 or any(
                max(overlap(s["box"], v["box"]), overlap(v["box"], s["box"])) > 0.29
                for v in main
            ):
                continue
            s["supplement"] = True
            main.append(s)
        out.extend(main)
    issues.append(
        dict(
            code="scan_review",
            page=page.number + 1,
            regions=len(parts),
            low=[s["id"] for s in out if s["confidence"] < 0.9],
        )
    )
    if not out and fallback:
        fallback(out)
    if not out:
        raise ValueError(
            f"No OCR text on scan page {page.number + 1}. Review the original."
        )
    return out


def extract(page, ocr, issues, layout=(), fallback=None):
    spans = get_spans(page)
    rect = page.rect
    images = []
    for info in page.get_image_info():
        r = rect & fitz.Rect(info["bbox"])
        if r.width > 2 and r.height > 2:
            images.append(rounded(r))
    scan = max((overlap(rect, b) for b in images), default=0) > 0.60
    visible = [s for s in spans if not s.get("hidden")]
    if (
        scan or (not visible and images and sum(overlap(rect, b) for b in images) > 0.6)
    ) and len("".join(s["text"] for s in visible)) < 30:
        recognized = paper_scan(page, rect, ocr, issues, fallback)
        from .scan import add_fractions, retry_lines

        retry_lines(page, ocr, recognized)
        add_fractions(page, layout, ocr, recognized, issues)
        # Keep visible overlays once, even in scanned pages carrying a short stamp.
        spans = visible + [
            s
            for s in recognized
            if not any(
                overlap(s["box"], v["box"]) > 0.68
                and s["text"].strip() == v["text"].strip()
                for v in visible
            )
        ]
        return spans, [], True
    if any(s.get("hidden") for s in spans):
        issues.append(dict(page=page.number + 1, code="hidden_layer_excluded"))
    spans = visible
    if any("\ufffd" in s["text"] for s in spans):
        issues.append(
            dict(
                page=page.number + 1,
                code="ambiguous_encoding",
                ids=[s["id"] for s in spans if "\ufffd" in s["text"]],
            )
        )
    if not spans and not images and page.get_drawings():
        return paper_scan(page, rect, ocr, issues, fallback), [], True
    # A native page can contain scanned paragraphs or a pasted table.
    # Read only uncovered raster areas with a text or table prediction.
    for k, b in enumerate(images[:]):
        if overlap(rect, b) < 0.025:
            continue
        regions = [
            d
            for d in layout
            if d["score"] > 0.75
            and d["type"]
            in ("abstract", "text", "table", "reference_content", "doc_title")
            and overlap(d["box"], b) > 0.80
            and not any(inside(s, d["box"]) for s in spans)
        ]
        if not regions:
            continue
        extra = [
            s
            for s in ocr.read(page, fitz.Rect(b), f"mix{k}")
            if not any(overlap(s["box"], v["box"]) > 0.45 for v in spans)
        ]
        if extra:
            spans.extend(extra)
            images.remove(b)
            issues.append(
                dict(
                    page=page.number + 1,
                    code="mixed_ocr_review",
                    box=b,
                    low=[s["id"] for s in extra if s["confidence"] < 0.90],
                )
            )
    return spans, images, False


def row_groups(spans, slack=0.48):
    """Cluster by baseline. Smaller references attach to their surrounding row."""
    result = []
    if not spans:
        return result
    em = median(s["size"] for s in spans)
    # Form rows from body-size baselines first. Superscripts should never
    # become the baseline to which a following subscript is compared.
    main = [s for s in spans if s["size"] >= 0.82 * em]
    for s in sorted(main, key=lambda s: s["y"]):
        if result and abs(result[-1][0]["y"] - s["y"]) < max(1.5, slack * em):
            result[-1].append(s)
        else:
            result.append([s])
    for s in (s for s in spans if s["size"] < 0.82 * em):
        row = min(result, key=lambda g: abs(g[0]["y"] - s["y"]))
        if abs(row[0]["y"] - s["y"]) < max(1.5, 0.57 * em):
            row.append(s)
        else:
            result.append([s])
    result.sort(key=lambda g: g[0]["y"])
    for g in result:
        g.sort(key=lambda s: s["box"][0])
    return result


def linestring(row, with_style=False):
    a = []
    prev = None
    for s in row:
        t = s["text"].replace("\u00ad", "-")
        if not t.strip():
            continue
        if prev and not (t[0].isspace() or prev["text"][-1].isspace()):
            gap = s["box"][0] - prev["box"][2]
            if gap > 0.16 * max(s["size"], prev["size"]):
                a.append(" ")
        a.append(t)
        prev = s
    return "".join(a).strip()


def detect_tables(page, spans, exclude, issues):
    if not page.get_drawings():
        return []
    try:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            hits = page.find_tables(strategy="lines_strict").tables
    except Exception as e:
        issues.append(dict(page=page.number + 1, code="table_detection", detail=str(e)))
        return []
    tables = []
    for t in hits:
        if (
            t.col_count < 2
            or t.row_count < 2
            or any(overlap(t.bbox, r) > 0.3 for r in exclude)
        ):
            continue
        content = [s for s in spans if inside(s, t.bbox)]
        if not content or len(content) < t.col_count:
            continue
        if any({s["id"] for s in content}.intersection(old["ids"]) for old in tables):
            issues.append(
                dict(page=page.number + 1, code="overlapping_grid", box=rounded(t.bbox))
            )
            continue
        cells = [list(cell) for row in t.rows for cell in row.cells if cell]
        xs = sorted(set(round(r[j], 1) for r in cells for j in (0, 2)))
        ys = sorted(set(round(r[j], 1) for r in cells for j in (1, 3)))
        if len(xs) != t.col_count + 1 or len(ys) != t.row_count + 1:
            issues.append(
                dict(page=page.number + 1, code="irregular_grid", box=rounded(t.bbox))
            )
            continue
        if len(xs) > MAX_COLUMN_EDGES:
            issues.append(
                dict(page=page.number + 1, code="grid_complex", box=rounded(t.bbox))
            )
            continue
        base = disjoint_grid(cells, xs, ys)
        if not base:
            issues.append(
                dict(page=page.number + 1, code="ambiguous_grid", box=rounded(t.bbox))
            )
            continue
        if set(map(tuple, base)) != {tuple(round(x, 1) for x in c) for c in cells}:
            issues.append(
                dict(
                    page=page.number + 1,
                    code="grid_overlap_resolved",
                    box=rounded(t.bbox),
                )
            )
        cells = []
        extra_y = set()
        column_lines = {}
        refined = []
        # Preserve merged stubs in adjacent bands. A broad grid box alone
        # never proves a row or column needs splitting.
        by_top = defaultdict(list)
        for cell in base:
            by_top[cell[1]].append(cell)
        items_by_top = defaultdict(list)
        for s in content:
            y = sum(s["box"][1::2]) / 2
            if not s.get("vertical") and ys[0] <= y < ys[-1]:
                items_by_top[ys[bisect_right(ys, y) - 1]].append(s)
        next_x = dict(zip(xs, xs[1:]))
        for y0, y1 in zip(ys, ys[1:]):
            band = by_top[y0]
            eligible = [c for c in band if c[3] == y1 and next_x[c[0]] == c[2]]
            items = items_by_top[y0]
            em = median([s["size"] for s in items] or [0])
            lines = row_groups(items) if em > 0 else []
            cuts = split_band(eligible, lines, em)
            if not cuts or cuts[0] <= y0 or cuts[-1] >= y1:
                cells.extend(band)
                continue
            extra_y.update(cuts)
            for cell in band:
                if cell not in eligible:
                    cells.append(cell)
                    continue
                x0, _, x1, _ = cell
                column_lines.setdefault((x0, x1), []).extend(lines)
                refined.append((x0, x1, y0, y1, cuts))
        extra_x = set()
        subcolumns = {}
        for (x0, x1), lines in column_lines.items():
            em = median(s["size"] for row in lines for s in row)
            subcolumns[x0, x1] = internal_columns(lines, x0, x1, em)
        for x0, x1, y0, y1, cuts in refined:
            sub = subcolumns[x0, x1]
            extra_x.update(sub)
            cells.extend(
                [x, a, u, b]
                for a, b in zip([y0] + cuts, cuts + [y1])
                for x, u in zip([x0] + sub, sub + [x1])
            )
        new_x = sorted(set(xs) | extra_x)
        # Word has a 63-column limit. Different subcolumn widths across
        # neighboring bands must not manufacture microscopic grid slivers.
        if (
            len(new_x) > MAX_COLUMN_EDGES
            or extra_x
            and min(np.diff(new_x)) < median(s["size"] for s in content) * 0.25
        ):
            cells = base
            issues.append(
                dict(page=page.number + 1, code="grid_complex", box=rounded(t.bbox))
            )
        else:
            xs = new_x
            ys = sorted(set(ys) | extra_y)
        cells.sort(key=lambda c: (c[1], c[0]))
        data = []
        assigned = set()
        for r, c, f, e, bucket in grid_buckets(cells, xs, ys, content):
            assigned.update(s["id"] for s in bucket)
            data.append(
                dict(
                    r=r,
                    c=c,
                    rs=f - r,
                    cs=e - c,
                    text="\n".join(linestring(row) for row in row_groups(bucket)),
                    ids=[s["id"] for s in bucket],
                )
            )
        if len(assigned) != len(content):
            issues.append(
                dict(page=page.number + 1, code="grid_unclaimed", box=rounded(t.bbox))
            )
            continue
        tables.append(
            dict(
                kind="table",
                box=rounded(t.bbox),
                ids=sorted(assigned),
                widths=[round(b - a, 2) for a, b in zip(xs, xs[1:])],
                heights=[round(b - a, 2) for a, b in zip(ys, ys[1:])],
                size=median(s["size"] for s in content),
                cells=data,
            )
        )
    return tables

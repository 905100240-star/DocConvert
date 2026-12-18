"""WordprocessingML compiler. All editable content is in the document flow."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import docx
import pymupdf as fitz
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.table import WD_TABLE_ALIGNMENT as TA
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def elem(name, **attrs):
    node = O(name)
    for k, v in attrs.items():
        node.set(qn("w:" + k), str(v))
    return node


def font(run, size, bold=False, italic=False, color=0, pos=0, face="宋体"):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), face)
    run.font.size = Pt(max(4, round(size * 2) * 0.5))
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(f"{int(color) & 0xFFFFFF:06X}")
    if pos > 0:
        run.font.superscript = True
    if pos < 0:
        run.font.subscript = True


def space(p, leading, before=0, align="left"):
    p.alignment = dict(
        left=Align.LEFT, center=Align.CENTER, right=Align.RIGHT, justify=Align.JUSTIFY
    )[align]
    pf = p.paragraph_format
    pf.space_before = Pt(max(0, before))
    pf.space_after = Pt(0)
    pf.line_spacing = Pt(leading)
    pf.widow_control = pf.keep_together = pf.keep_with_next = False
    prop = p._p.get_or_add_pPr()
    prop.append(elem("w:snapToGrid", val=0))
    for name in ["autoSpaceDE", "autoSpaceDN"]:
        prop.append(elem("w:" + name, val=0))


def equation(p, expr, size, system=None):
    """Small trusted notation: [a/b] fraction, x_{i}^{2}, ∑_{i}^{N}."""
    from .math_structure import grouped_scripts

    math = O("m:oMath")
    ppr = p._p.get_or_add_pPr()
    if ppr.find(qn("w:rPr")) is None:
        mark = elem("w:rPr")
        mark.append(elem("w:sz", val=round(size * 2)))
        ppr.append(mark)

    def node(parent, s):
        def child(parent, name):
            x = O("m:" + name)
            parent.append(x)
            return x

        groups = grouped_scripts(s)
        length = len(s)
        while s:
            at = length - len(s)
            if at in groups:
                base, lower, upper, stop = groups[at]
                obj = child(
                    parent,
                    "sSubSup" if lower and upper else "sSub" if lower else "sSup",
                )
                node(child(obj, "e"), base)
                if lower:
                    node(child(obj, "sub"), lower)
                if upper:
                    node(child(obj, "sup"), upper)
                s = s[stop - at :]
                continue
            blank = re.match(r"\(▲\)([①-⑳])", s)
            if blank:
                low = child(parent, "limLow")
                line = child(child(low, "e"), "bar")
                prop = child(line, "barPr")
                child(prop, "pos").set(qn("m:val"), "bot")
                node(child(line, "e"), "( ▲ )")
                node(child(low, "lim"), blank[1])
                s = s[blank.end() :]
                continue
            f = re.match(r"\[([^\[\]/]+)/([^\[\]/]+)\]", s)
            sub = re.match(r"([^\s])_\{([^{}]+)\}(?:\^\{([^{}]+)\})?", s)
            sup = re.match(r"([^\s])\^\{([^{}]+)\}", s)
            if f:
                x = child(parent, "f")
                node(child(x, "num"), f[1])
                node(child(x, "den"), f[2])
                s = s[f.end() :]
            elif sub or sup:
                v = sub or sup
                x = child(
                    parent, "sSubSup" if sub and sub[3] else "sSub" if sub else "sSup"
                )
                node(child(x, "e"), v[1])
                node(child(x, "sub" if sub else "sup"), v[2])
                if sub and sub[3]:
                    node(child(x, "sup"), sub[3])
                s = s[v.end() :]
            else:
                m = re.search(r"\[[^\[\]/]+/[^\[\]/]+\]|[^\s][_^]\{|\(▲\)[①-⑳]", s[1:])
                k = m.start() + 1 if m else len(s)
                if groups:
                    k = min(
                        k,
                        min((start - at for start in groups if start > at), default=k),
                    )
                r = child(parent, "r")
                pr = elem("w:rPr")
                pr.append(elem("w:rFonts", ascii="Cambria Math", hAnsi="Cambria Math"))
                pr.append(elem("w:sz", val=round(size * 2)))
                r.append(pr)
                t = child(r, "t")
                t.text = s[:k]
                t.set(qn("xml:space"), "preserve")
                s = s[k:]

    if system:
        tail = "".join(system)
        if not expr.endswith(tail) or len(system) < 2:
            raise ValueError("Invalid equation system")
        node(math, expr.removesuffix(tail))
        delim = O("m:d")
        prop = O("m:dPr")
        for name, value in (("begChr", "{"), ("endChr", "")):
            char = O("m:" + name)
            char.set(qn("m:val"), value)
            prop.append(char)
        delim.append(prop)
        e = O("m:e")
        arr = O("m:eqArr")
        for part in system:
            line = O("m:e")
            node(line, part)
            arr.append(line)
        e.append(arr)
        delim.append(e)
        math.append(delim)
    else:
        node(math, expr)
    p._p.append(math)


def make_table(doc, widths, rows, border, margin=18):
    if isinstance(doc, docx.document.Document):
        t = doc.add_table(rows=rows, cols=len(widths))
    else:
        t = doc.add_table(rows=rows, cols=len(widths))
        for p in doc.paragraphs:
            if all(node.tag == qn("w:pPr") for node in p._p):
                space(p, 1)
    t.autofit = False
    t.alignment = TA.CENTER
    tp = t._tbl.tblPr
    tw = tp.find(qn("w:tblW"))
    tw.set(qn("w:type"), "dxa")
    tw.set(qn("w:w"), str(round(sum(widths) * 20)))
    for c, w in zip(t.columns, widths):
        c.width = Pt(w)
    borders = elem("w:tblBorders")
    for side in ["top", "bottom", "left", "right", "insideH", "insideV"]:
        borders.append(
            elem("w:" + side, val="single" if border else "nil", sz=4, color="808080")
        )
    tp.append(borders)
    mar = elem("w:tblCellMar")
    for side in ["left", "right", "top", "bottom"]:
        mar.append(
            elem("w:" + side, w=margin if side in ("left", "right") else 0, type="dxa")
        )
    tp.append(mar)
    for row in t.rows:
        for c, w in zip(row.cells, widths):
            c.width = Pt(w)
            c.vertical_alignment = VA.CENTER
    return t


def render_table(doc, b, width, scale):
    from .table_scripts import table_runs

    widths = b["widths"]
    heights = b["heights"]
    ratio = min(1, width / sum(widths))
    t = make_table(doc, [w * ratio for w in widths], len(heights), True)
    if "grid_left" in b:
        inset = max(0, min(b["grid_left"], width - sum(widths) * ratio))
        t.alignment = TA.LEFT
        t._tbl.tblPr.insert_element_before(
            elem("w:tblInd", type="dxa", w=round(inset * 20)),
            "w:tblBorders",
            "w:tblLayout",
            "w:tblCellMar",
        )
    if b.get("repeat_header"):
        t.rows[0]._tr.get_or_add_trPr().append(elem("w:tblHeader"))
    factor = scale * 0.95
    if b.get("grid_scale"):
        factor = min(1, scale / b["grid_scale"])
    for row, h in zip(t.rows, heights):
        row.height = Pt(max(6, h * factor))
    # Table.cell() rebuilds the complete logical grid on each lookup.
    # Capture proxies before disjoint merges while all cells are unmerged.
    grid = [row.cells for row in t.rows]
    for cell in b["cells"]:
        i, j = cell["r"], cell["c"]
        c = grid[i][j]
        if cell["rs"] > 1 or cell["cs"] > 1:
            c = c.merge(grid[i + cell["rs"] - 1][j + cell["cs"] - 1])
        p = c.paragraphs[0]
        size = max(5, b["size"] * min(1, ratio) * scale - 0.4)
        if cell.get("scan_lines"):
            c.vertical_alignment = VA.TOP
            leading = size * 1.19
            cursor = 0
            for index, line in enumerate(cell["scan_lines"]):
                if index:
                    p = c.add_paragraph()
                target = line["baseline"] * factor - size
                gap = max(0, target - cursor)
                space(p, leading, gap)
                cursor += gap + leading
                # Offsets are relative to the merged cell edge. Subtract
                # the same half-side margin used by make_table (twips).
                left, *stops = [
                    Pt(max(0, x * ratio - 18 / 20)) for x in line["offsets"]
                ]
                pf = p.paragraph_format
                pf.left_indent = left
                for stop in stops:
                    pf.tab_stops.add_tab_stop(stop)
                font(p.add_run(line["text"]), size, cell.get("bold", False))
            continue
        space(p, size * 1.19, 0, cell.get("align", "left"))
        if cell.get("expr"):
            equation(p, cell["expr"], size)
            p.paragraph_format.line_spacing = 1.0
        else:
            for text, pos in table_runs(cell):
                font(p.add_run(text), size, cell.get("bold", False), pos=pos)
    return t


def picture(page, box, parts=None, *, vector_region=False):
    clip = page.rect & fitz.Rect(box)
    # A separately validated path drawing can be larger than a text-page
    # image. Never admit a whole sheet, embedded bitmap or ordinary text.
    if clip.get_area() > 0.51 * page.rect.get_area() and not (
        vector_region
        and clip.width < page.rect.width
        and clip.height < page.rect.height
        and not page.get_image_info()
        and not page.get_text("words")
        and page.get_cdrawings()
    ):
        raise ValueError("Full-page raster output is not allowed")
    px = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=fitz.Rect(box), alpha=False)
    if parts:
        out = fitz.Pixmap(px.colorspace, px.irect, False)
        out.clear_with(255)
        for rect in parts:
            out.copy(px, (fitz.Rect(rect) * fitz.Matrix(3, 3)).irect & px.irect)
        px = out
    return BytesIO(px.tobytes("png"))


def paragraph(doc):
    if not isinstance(doc, docx.document.Document) and len(doc.paragraphs) == 1:
        p = doc.paragraphs[0]
        if not p.runs and len(p._p) == 0:
            return p
    return doc.add_paragraph()


def emit(doc, src, b, width, scale, space_scale, gap, *, align_math=False):
    kind = b["kind"]
    if kind == "table":
        if b.get("method") == "ruled_scan" and isinstance(doc, docx.document.Document):
            body = doc._element.body
            if len(body) > 1 and body[-2].tag == qn("w:p") and gap > 0:
                doc.paragraphs[-1].paragraph_format.space_after = Pt(gap * space_scale)
        render_table(doc, b, width, scale)
        return
    if kind == "panel":
        sizes = [u * width / sum(b["widths"]) for u in b["widths"]]
        placed = b.get("placed")
        if placed and isinstance(doc, docx.document.Document):
            # Keep adjacent question tables distinct. Shared cell margins
            # otherwise displace the preceding question in some renderers.
            body = doc._element.body
            if len(body) > 1 and body[-2].tag == qn("w:tbl"):
                space(doc.add_paragraph(), max(1, gap * space_scale))
            elif gap > 0.05 and doc.paragraphs:
                doc.paragraphs[-1].paragraph_format.space_after = Pt(gap * space_scale)
        t = make_table(
            doc, sizes, len(b["rows"]), b.get("border", False), 0 if placed else 15
        )
        for row, values in zip(t.rows, b["rows"]):
            for j, (cell, items) in enumerate(zip(row.cells, values)):
                side_by_side = b.get("method") in (
                    "parallel_drawings", "stacked_drawings", "staggered_drawings"
                )
                if side_by_side:
                    cell.vertical_alignment = VA.TOP
                    last_bottom = b["box"][1]
                for v in items:
                    inset = 0
                    if side_by_side:
                        # Position within the shared band. Other panel kinds
                        # retain their existing vertical alignment.
                        inset = max(0, v["box"][1] - last_bottom)
                        last_bottom = v["box"][3]
                    emit(
                        cell,
                        src,
                        v,
                        sizes[j] - (0.1 if placed else 2),
                        scale,
                        space_scale,
                        inset,
                        align_math=placed
                        and b.get("method") in ("formula_grid", "exercise_row"),
                    )
        return
    p = paragraph(doc)
    if kind == "figure":
        box = b["box"]
        if choice := b.get("choice"):
            size = max(5, min(choice["size"] * scale, width * 0.20))
            tag = p.add_run(choice["text"] + " ")
            font(tag, size)
            width = max(
                5,
                width
                - size * (0.7 * len(choice["text"]) + 0.6)
                - (size + 4 if "offset" in b else 2),
            )
        offset = min(b.get("offset", 0), max(0, width - 3))
        w = max(1, min(width - offset, b.get("width", box[2] - box[0]))) * min(
            1, scale + 0.025
        )
        if "offset" in b:
            space(p, 12, (gap + b.get("graphic_gap", 0)) * space_scale, "left")
            p.paragraph_format.left_indent = Pt(offset)
            if choice and choice.get("box"):
                label = choice["box"]
                # A single option label and its picture share a paragraph.
                shift = (box[3] - (label[1] + label[3]) / 2) * w / max(
                    1, box[2] - box[0]
                ) - size * 0.38
                if shift > 1:
                    tag._r.get_or_add_rPr().insert_element_before(
                        elem("w:position", val=round(min(shift, 200) * 2)), "w:sz"
                    )
        else:
            space(p, 12, min(5, gap) * space_scale, "center")
        p.paragraph_format.line_spacing = 1.0
        from .scan_codes import picture as code_picture

        pic = p.add_run().add_picture(
            code_picture(src, box)
            if b.get("source_code")
            else picture(
                src,
                box,
                b.get("clip_parts"),
                vector_region=b.get("vector_region", False),
            ),
            width=Pt(w),
        )
        pic._inline.docPr.set("descr", b.get("alt", ""))
    elif kind == "math":
        space(p, 14, 2, "center")
        p.paragraph_format.line_spacing = 1.0
        equation(p, b["expr"], max(7, (8 if len(b["expr"]) > 60 else 9) * scale))
    else:
        role = b.get("role", "body")
        size = b["size"] * scale
        if role == "heading":
            p.style = "Heading 1" if b.get("heading_level", 2) == 1 else "Heading 2"
        if role == "caption":
            p.style = "Caption"
        leading = max(size * 1.08, b.get("leading", size * 1.27) * space_scale)
        space(p, leading, b.get("before", gap) * space_scale, b.get("align", "left"))
        if b.get("indent"):
            p.paragraph_format.first_line_indent = Pt(b["indent"])
        if b.get("offset"):
            p.paragraph_format.first_line_indent = Pt(b["offset"])
        if "continuation" in b:
            p.paragraph_format.left_indent = Pt(b["continuation"])
            p.paragraph_format.first_line_indent = Pt(b["offset"] - b["continuation"])
            p.paragraph_format.right_indent = Pt(b["right_space"])
        if b.get("rule"):
            borders = elem("w:pBdr")
            borders.append(
                elem(
                    "w:bottom",
                    val="single",
                    sz=12,
                    space=b.get("rule_gap", 4),
                    color=b["rule"],
                )
            )
            p._p.get_or_add_pPr().insert_element_before(
                borders, "w:snapToGrid", "w:spacing", "w:ind", "w:jc"
            )
        for pos in b.get("tabs", []):
            p.paragraph_format.tab_stops.add_tab_stop(Pt(pos))
        runs = b.get("runs", [dict(text=b.get("text", ""))])
        for ix, r in enumerate(runs):
            if r.get("icon"):
                rect = fitz.Rect(r["icon"])
                p.add_run().add_picture(
                    picture(src, rect), width=Pt(rect.width * scale)
                )
                p.paragraph_format.line_spacing = 1.0
                continue
            if r.get("expr"):
                if ix and (
                    r.get("display")
                    or (runs[ix - 1].get("expr") and r["text"].startswith(" "))
                ):
                    font(p.add_run("　 "), size)
                elif r["text"].startswith(" "):
                    font(p.add_run(" "), size)
                equation(p, r["expr"].removesuffix("="), size, r.get("system"))
                if r["expr"].endswith("="):
                    font(p.add_run("="), size)
                if r["text"].endswith(" "):
                    font(p.add_run(" "), size)
                p.paragraph_format.line_spacing = 1.0
                continue
            for j, t in enumerate(
                r["text"].split("$") if b.get("markup") else [r["text"]]
            ):
                if j % 2:
                    equation(p, t.rstrip("=") if t.endswith("=") else t, size)
                    if t.endswith("="):
                        font(p.add_run("="), size)
                    p.paragraph_format.line_spacing = 1.0
                elif t:
                    if "wrap_at" in b and len(runs) == 1 and not b.get("markup"):
                        k = b["wrap_at"]
                        t = t[:k] + "\n" + t[k:]
                    if r.get("field_stop"):
                        from docx.enum.text import WD_TAB_LEADER

                        pf = p.paragraph_format
                        pf.tab_stops.add_tab_stop(
                            Pt(r["field_stop"]),
                            leader=WD_TAB_LEADER.LINES
                            if r.get("underline")
                            else WD_TAB_LEADER.SPACES,
                        )
                        run = p.add_run("\t")
                        font(run, size)
                        continue
                    run = p.add_run(t)
                    font(
                        run,
                        size,
                        b.get("bold") or r.get("bold", False),
                        r.get("italic", False),
                        r.get("color", 0) or (0x855D48 if b.get("bronze") else 0),
                        r.get("pos", 0),
                        "黑体" if b.get("bold") else "宋体",
                    )
                    if r.get("underline"):
                        run.underline = True
                    if r.get("field_width"):
                        spacing = max(-0.8 * size, r["field_width"] * scale - size)
                        run._r.get_or_add_rPr().insert_element_before(
                            elem("w:spacing", val=round(spacing * 20)), "w:sz"
                        )
                    elif b.get("tracking"):
                        run._r.get_or_add_rPr().insert_element_before(
                            elem("w:spacing", val=round(20 * b["tracking"])), "w:sz"
                        )
                    if r.get("shade"):
                        run._r.get_or_add_rPr().append(
                            elem("w:shd", val="clear", fill=r["shade"])
                        )
        # Word centers a display equation by default even in a left-aligned
        # cell. Give single equations their own explicit OMML justification.
        if align_math and len(runs) == 1 and not p.runs:
            math = p._p.find(qn("m:oMath"))
            if math is not None:
                display = O("m:oMathPara")
                props = O("m:oMathParaPr")
                align = O("m:jc")
                align.set(qn("m:val"), "left")
                props.append(align)
                display.append(props)
                display.append(math)
                p._p.append(display)


def column_flow(ir, pg, c):
    """Single authoritative output sequence for the compiler and its readback."""
    if pg.get("aligned"):
        return c["blocks"]
    if pg.get("scan") and not ir.get("review") and ir.get("specialist_calls"):
        return scan_neighbors(c["blocks"])
    return group_neighbors(c["blocks"])


def running_line(p, page, role):
    style = page.get(role + "_style", {})
    size = style.get("size", 8)
    side = style.get("align", "center")
    space(p, size * 1.25, align=side)
    indent = style.get("indent", 0)
    if indent and side == "left":
        p.paragraph_format.left_indent = Pt(indent)
    if indent and side == "right":
        p.paragraph_format.right_indent = Pt(indent)
    font(p.add_run(page.get(role, "")), size, color=0x665D56 if role == "footer" else 0)


def compile_doc(pdf, ir, path, scales=None):
    from .scan_layers import emit_layer

    d = docx.Document()
    normal = d.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    for sty in ("Heading 1", "Heading 2", "Caption"):
        d.styles[sty].font.color.rgb = RGBColor.from_string("000000")
    for i, pg in enumerate(ir["pages"]):
        src = pdf[i]
        layers = pg.get("scan_layers", [])
        from .pdf_layers import KINDS, same_appearances, separate

        declared = [l for l in layers if l["kind"] in KINDS]
        blobs = {}
        if declared:
            src, scratch, observed, blobs = separate(src)
            if not same_appearances(observed, declared):
                raise ValueError("PDF appearance inventory changed")
        scale, ss = (scales or {}).get(i, pg.get("scale", [1.0, 1.0]))
        w, h = pg["width"], pg["height"]
        l, t, r, b = pg["margins"]
        for k, band in enumerate(
            pg["sections"] or [dict(columns=[dict(width=w - l - r, blocks=[])], gap=0)]
        ):
            if i == k == 0:
                sec = d.sections[0]
            else:
                sec = d.add_section(WD_SECTION.CONTINUOUS if k else WD_SECTION.NEW_PAGE)
                space(d.paragraphs[-1], 1)
                font(d.paragraphs[-1].add_run(""), 1)
            sec.orientation = WD_ORIENT.LANDSCAPE if w > h else WD_ORIENT.PORTRAIT
            sec.page_width = Pt(w)
            sec.page_height = Pt(h)
            sec.left_margin = Pt(l)
            sec.top_margin = Pt(t)
            sec.right_margin = Pt(r)
            sec.bottom_margin = Pt(b)
            sec.header_distance = Pt(pg.get("header_style", {}).get("distance", 10))
            sec.footer_distance = Pt(
                pg.get("footer_style", {}).get("distance", max(9, b * 0.48))
            )
            prop = sec._sectPr
            grid = prop.find(qn("w:docGrid"))
            if grid is not None:
                prop.remove(grid)
            cols = prop.find(qn("w:cols"))
            cols.clear()
            cols.set(qn("w:num"), str(len(band["columns"])))
            cols.set(qn("w:space"), str(round(band["gap"] * 20)))
            if len(band["columns"]) > 1:
                cols.set(qn("w:equalWidth"), "0")
                for j, c in enumerate(band["columns"]):
                    cols.append(
                        elem(
                            "w:col",
                            w=round(c["width"] * 20),
                            space=round(band["gap"] * 20)
                            if j < len(band["columns"]) - 1
                            else 0,
                        )
                    )
            if k == 0:
                if pg.get("header") or (i and ir["pages"][i - 1].get("header")):
                    sec.header.is_linked_to_previous = False
                    hp = sec.header.paragraphs[0]
                    running_line(hp, pg, "header")
                sec.footer.is_linked_to_previous = False
                p = sec.footer.paragraphs[0]
                if pg.get("native_flow") and not pg.get("footer"):
                    space(p, 1)
                    sec.footer_distance = Pt(1)
                else:
                    running_line(p, pg, "footer")
            for j, c in enumerate(band["columns"]):
                if j:
                    p = d.add_paragraph()
                    space(p, 1)
                    p.add_run().add_break(WD_BREAK.COLUMN)
                last = None
                flow = column_flow(ir, pg, c)
                practice = (
                    sum(b.get("method") == "exercise_row" for b in c["blocks"]) >= 2
                )
                for index, obj in enumerate(flow):
                    box = obj.get("box")
                    gap = 0
                    if box and last:
                        gap = min(160 if practice else 24, max(0, box[1] - last[3] - 1))
                    elif box and k == 0:
                        gap = min(32, max(0, box[1] - t))
                    elif box and not ir.get("review"):
                        gap = min(32, max(0, box[1] - band["top"] - 3))
                    gap = pg.get("spacing", {}).get(f"{k}.{j}.{index}", gap)
                    if layers:
                        prior = len(d._element.body)
                    emit(d, src, obj, c["width"], scale, ss, gap)
                    if layers:
                        # A source graphic follows this sheet's first
                        # flow object. No spacer paragraph, textbox or image
                        # of the ordinary body is used.
                        anchor = d._element.body[prior - 1]
                        from docx.text.paragraph import Paragraph

                        p = Paragraph(next(anchor.iter(qn("w:p"))), d)
                        for layer in layers:
                            emit_layer(p, src, layer, blobs, pg["source"])
                        layers = []
                    last = box
        if layers:
            # A signed page may contain only a stamp and no printed body.
            p = d.add_paragraph()
            space(p, 1)
            for layer in layers:
                emit_layer(p, src, layer, blobs, pg["source"])
    d.core_properties.title = Path(path).stem
    d.core_properties.author = "FlowDoc"
    d.save(path)


def _parallel_drawings(group):
    """A contiguous text band beside several independent tall illustrations."""
    from .parse import union
    from statistics import median

    pictures = sorted(
        (v for v in group if v["kind"] == "figure"), key=lambda v: v["box"][0]
    )
    text = [v for v in group if v["kind"] == "p"]
    if len(pictures) < 2 or len(text) < 2 or len(text) + len(pictures) != len(group):
        return
    if any(p.get("choice") or p.get("width") for p in pictures):
        return
    if any(p.get("lines") != 1 or not p.get("size") for p in text):
        return
    em = median(p["size"] for p in text)
    l, t, r, u = union(text)
    if u - t < 2 * em or r - l < 3 * em:
        return
    for a, b in zip(pictures, pictures[1:]):
        if a["box"][2] > b["box"][0]:
            return
    top = max(p["box"][1] for p in pictures)
    bottom = min(p["box"][3] for p in pictures)
    # The illustrations share one vertical band, with real horizontal
    # separation from all lines of the neighbouring paragraph.
    if min(bottom, u) - max(top, t) < 0.55 * max(
        u - t, max(p["box"][3] - p["box"][1] for p in pictures)
    ):
        return
    if any(b["box"][1] < a["box"][3] - em * 0.3 for a, b in zip(text, text[1:])):
        return
    cells = [[p] for p in pictures]
    if pictures[0]["box"][0] - r > em * 0.25:
        cells.insert(0, text)
    elif l - pictures[-1]["box"][2] > em * 0.25:
        cells.append(text)
    else:
        return
    widths = [union(c)[2] - union(c)[0] for c in cells]
    return dict(
        kind="panel",
        box=union(group),
        widths=widths,
        rows=[cells],
        method="parallel_drawings",
    )


def scan_neighbors(blocks):
    """Preserve side-by-side text and figures without changing ownership of any block."""
    from .parse import union

    groups = []
    for block in blocks:
        if not block.get("box"):
            yield from group_neighbors(blocks)
            return
        if not groups or block["box"][1] >= max(x["box"][3] for x in groups[-1]) - 1.5:
            groups.append([])
        groups[-1].append(block)
    for group in groups:
        if paired := _parallel_drawings(group):
            yield paired
            continue
        for pivot in sorted(group, key=lambda v: v["box"][1] - v["box"][3]):
            if pivot["kind"] not in ("table", "figure") or len(group) < 2:
                continue
            side = [x for x in group if x is not pivot]
            a, b, c, d = pivot["box"]
            l, t, r, u = union(side)
            if not (a > r - 1.5 or c - 1.5 < l) or min(d, u) - max(b, t) < 0.5 * min(
                d - b, u - t
            ):
                continue
            if pivot["kind"] == "figure" and not all(x["kind"] == "p" for x in side):
                if not (
                    any(x.get("method") == "inline_icons" for x in side)
                    and all(x["kind"] == "p" or x.get("choice") for x in side)
                ):
                    continue
            if pivot["kind"] == "figure" and len(side) == 1 and c - a > r - l:
                continue
            if any(x["kind"] == "p" and x["lines"] > 1 for x in side):
                continue
            side_flow = list(group_neighbors(side, aligned=True))
            widths = [c - a + 2, r - l + 6]
            rows = [[pivot], side_flow]
            if a > r:
                rows.reverse()
                widths.reverse()
            yield dict(kind="panel", box=union(group), widths=widths, rows=[rows])
            break
        else:
            yield from group_neighbors(group, aligned=True)


def group_neighbors(blocks, aligned=False):
    """Keep distinct, side-by-side native tables in the same visual row."""
    j = 0
    while j < len(blocks):
        a = blocks[j]
        if a["kind"] == "figure" and "width" not in a and j + 1 < len(blocks):
            group = [a]
            for b in blocks[j + 1 :]:
                if b["kind"] != "figure":
                    break
                _, t, _, d = a["box"]
                _, y, _, u = b["box"]
                if abs(t - y) > 8 and not (
                    aligned and min(d, u) - max(t, y) > 0.55 * min(d - t, u - y)
                ):
                    break
                if any(
                    min(c["box"][2], b["box"][2]) > max(c["box"][0], b["box"][0]) + 1
                    for c in group
                ):
                    break
                group.append(b)
            if len(group) > 1:
                group.sort(key=lambda ob: ob["box"][0])
                yield dict(
                    kind="panel",
                    widths=[
                        o["box"][2]
                        - o["box"][0]
                        + 2 * o.get("choice", {}).get("size", 0)
                        for o in group
                    ],
                    rows=[[[o] for o in group]],
                    box=[
                        group[0]["box"][0],
                        a["box"][1],
                        group[-1]["box"][2],
                        max(o["box"][3] for o in group),
                    ],
                )
                j += len(group)
                continue
        if a["kind"] == "table" and j + 1 < len(blocks):
            b = blocks[j + 1]
            if b["kind"] == "table" and min(a["box"][3], b["box"][3]) > max(
                a["box"][1], b["box"][1]
            ):
                first, second = sorted((a, b), key=lambda item: item["box"][0])
                x, y = first["box"], second["box"]
                gap = (y[0] - x[2]) / 2
                if gap <= 0:
                    yield a
                    j += 1
                    continue
                yield dict(
                    kind="panel",
                    widths=[x[2] - x[0] + gap, y[2] - y[0] + gap],
                    rows=[[[first], [second]]],
                    box=[x[0], min(x[1], y[1]), y[2], max(x[3], y[3])],
                )
                j += 2
                continue
        yield a
        j += 1

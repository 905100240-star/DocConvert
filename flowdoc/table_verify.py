"""Verify each data cell in its own Word table, including nested layout cells."""

from docx.oxml.ns import qn

from .write import column_flow


def _notation(node):
    """Invert the emitted OMML subset without flattening powers or fractions."""
    if node.tag == qn("m:t"):
        return node.text or ""
    if node.tag == qn("m:f"):
        return (
            "["
            + _notation(node.find(qn("m:num")))
            + "/"
            + _notation(node.find(qn("m:den")))
            + "]"
        )
    if node.tag in (qn("m:sub"), qn("m:sup")):
        prefix = "_" if node.tag == qn("m:sub") else "^"
        return prefix + "{" + "".join(map(_notation, node)) + "}"
    return "".join(map(_notation, node))


def _value(cell):
    math = list(cell.iter(qn("m:oMath")))
    spaces = {qn("w:tab"): "\t", qn("w:br"): "\n", qn("w:cr"): "\n"}
    parts = []
    scripts = []
    offset = 0
    # Paragraph boundaries carry content in multi-line scan cells, just
    # like explicit line breaks in the single-paragraph table writer.
    for index, run in enumerate(cell.iter(qn("w:p"), qn("w:r"))):
        if run.tag == qn("w:p"):
            if index:
                parts.append("\n")
                offset += 1
            continue
        piece = "".join(
            (n.text or "") if n.tag == qn("w:t") else spaces.get(n.tag, "")
            for n in run.iter()
        )
        align = run.find(qn("w:rPr") + "/" + qn("w:vertAlign"))
        if align is not None:
            sign = {"superscript": 1, "subscript": -1, "baseline": 0}.get(
                align.get(qn("w:val"))
            )
            if sign is None:
                raise ValueError("Unknown vertical alignment in table")
            if sign:
                scripts.append((offset, offset + len(piece), sign))
        parts.append(piece)
        offset += len(piece)
    words = "".join(parts)
    if not math:
        return words, None, tuple(scripts)
    if len(math) != 1 or words:
        raise ValueError("Unexpected mixed content in data cell")
    return "", "".join(_notation(math[0]).split()), ()


def _verify(table, block):
    cols = len(block["widths"])
    rows = len(block["heights"])
    expected = {}
    for item in block["cells"]:
        i, j, rs, cs = (item[k] for k in ("r", "c", "rs", "cs"))
        if min(i, j) < 0 or min(rs, cs) < 1 or i + rs > rows or j + cs > cols:
            raise ValueError("Invalid data cell coordinates")
        expr = item.get("expr")
        value = (
            ("", "".join(expr.split()), ())
            if expr
            else (
                item["text"].replace("\r", "\n"),
                None,
                tuple(
                    (s["start"], s["end"], s["pos"])
                    for s in item.get("script_ranges", ())
                ),
            )
        )
        for row in range(i, i + rs):
            if (row, j) in expected:
                raise ValueError("Repeated data cell")
            continuation = row != i
            merge = "continue" if continuation else "restart" if rs > 1 else None
            expected[row, j] = cs, merge, ("", None, ()) if continuation else value
    xml_rows = table.findall(qn("w:tr"))
    grid = table.findall(qn("w:tblGrid") + "/" + qn("w:gridCol"))
    if len(grid) != cols or len(xml_rows) != rows:
        raise ValueError("Data table dimensions changed")
    for i, row in enumerate(xml_rows):
        j = 0
        for cell in row.findall(qn("w:tc")):
            span = cell.find(qn("w:tcPr") + "/" + qn("w:gridSpan"))
            cs = int(span.get(qn("w:val"))) if span is not None else 1
            v = cell.find(qn("w:tcPr") + "/" + qn("w:vMerge"))
            merge = None if v is None else v.get(qn("w:val"), "continue")
            if (cs, merge, _value(cell)) != expected.pop((i, j), None):
                raise ValueError(f"Data cell or merge changed at ({i}, {j})")
            j += cs
        if j != cols:
            raise ValueError("Data table row width changed")
    if expected:
        raise ValueError("Missing data cell")


def _inside(container, blocks):
    tables = container.findall(qn("w:tbl"))
    sequence = [b for b in blocks if b["kind"] in ("table", "panel")]
    if len(tables) != len(sequence):
        raise ValueError("Data or layout table count changed")
    count = 0
    for table, obj in zip(tables, sequence):
        if obj["kind"] == "table":
            if table.find(".//" + qn("w:tbl")) is not None:
                raise ValueError("Unexpected nested data table")
            _verify(table, obj)
            count += 1
            continue
        rows = table.findall(qn("w:tr"))
        if len(rows) != len(obj["rows"]):
            raise ValueError("Layout table rows changed")
        for row, groups in zip(rows, obj["rows"]):
            cells = row.findall(qn("w:tc"))
            if len(cells) != len(groups):
                raise ValueError("Layout table columns changed")
            for cell, group in zip(cells, groups):
                count += _inside(cell, group)
    return count


def verify_data_tables(ir, body):
    """Return the number of validated data tables. Exclude layout wrappers."""
    root = body.find(qn("w:body")) if body.tag == qn("w:document") else body
    blocks = (
        block
        for page in ir["pages"]
        for section in page["sections"]
        for col in section["columns"]
        for block in column_flow(ir, page, col)
    )
    return _inside(root, blocks)

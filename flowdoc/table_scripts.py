"""Map native baseline offsets onto immutable cell text. Never infer a character."""

from unicodedata import decomposition

from .parse import row_groups


def _script(base, previous, mark):
    em = base["size"]
    if not 0.4 <= mark["size"] / em <= 0.82:
        return 0
    # Already encoded script glyphs must not be raised or lowered twice.
    if any(decomposition(c).startswith(("<super>", "<sub>")) for c in mark["text"]):
        return 0
    left, top, right, bottom = mark["box"]
    _, a, _, b = base["box"]
    gap = left - previous["box"][2]
    overlap = min(bottom, b) - max(top, a)
    # A tight horizontal attachment and a shared line band distinguish
    # scripts from detached notes, smaller row headings and wrapped text.
    if (
        not -0.2 * em <= gap <= 0.2 * em
        or right <= previous["box"][2]
        or overlap < min(bottom - top, b - a) / 3
    ):
        return 0
    shift = (base["y"] - mark["y"]) / em
    centre = (a + b - top - bottom) / (2 * em)
    if not 0.12 <= abs(shift) <= 0.6 or abs(centre) < 0.1 or centre * shift <= 0:
        return 0
    return 1 if shift > 0 else -1


def _marks(cell, lookup):
    ids = cell.get("ids", [])
    if cell.get("expr") or len(ids) < 2 or len(ids) != len(set(ids)):
        return []
    spans = [lookup.get(k) for k in ids]
    if any(
        not s
        or s.get("source") != "pdf"
        or s.get("vertical")
        or s.get("hidden")
        or s.get("expr")
        or s.get("size", 0) <= 0
        or "y" not in s
        or not s.get("box")
        or not s.get("text", "").strip()
        for s in spans
    ):
        return []
    rows = row_groups(spans)
    lines = cell["text"].split("\n")
    if len(rows) != len(lines):
        # Many tiny runs can dominate the median and make the grouping
        # above split a single formula line. The larger glyphs must give
        # exactly the existing line count and a unique home for each mark.
        em = max(s["size"] for s in spans)
        rows = row_groups([s for s in spans if s["size"] > 0.82 * em])
        if len(rows) != len(lines):
            return []
        for s in spans:
            if s["size"] > 0.82 * em:
                continue
            near = [r for r in rows if abs(r[0]["y"] - s["y"]) <= 0.6 * em]
            if len(near) != 1:
                return []
            near[0].append(s)
        for row in rows:
            row.sort(key=lambda s: s["box"][0])
    result = []
    offset = 0
    for row, line in zip(rows, lines):
        # Whitespace can be synthesized at native span boundaries. Align
        # non-whitespace characters in order; slice only the original value.
        indices = [i for i, c in enumerate(line) if not c.isspace()]
        compact = "".join(line[i] for i in indices)
        at = 0
        base = previous = None
        previous_position = 0
        for span in row:
            token = "".join(span["text"].replace("\u00ad", "-").split())
            if not compact.startswith(token, at):
                return []
            end = at + len(token)
            position = _script(base, previous, span) if base else 0
            # Lower and upper scripts can start at the same x. Require the
            # opposite baseline displacement and independent attachment to
            # the same base; never use the value or length to choose a side.
            if not position and previous_position:
                paired = _script(base, base, span)
                if paired == -previous_position:
                    position = paired
            if position:
                start, stop = indices[at], indices[end - 1] + 1
                result.append(
                    {
                        "start": offset + start,
                        "end": offset + stop,
                        "pos": position,
                        "id": span["id"],
                    }
                )
            else:
                base = span
            previous = span
            previous_position = position
            at = end
        if at != len(compact):
            return []
        offset += len(line) + 1
    return result


def _tables(blocks):
    for block in blocks:
        if block["kind"] == "table":
            yield block
        elif block["kind"] == "panel":
            for row in block["rows"]:
                for group in row:
                    yield from _tables(group)


def prepare_table_scripts(ir):
    """Annotate native cells after layout, returning the number of marked cells."""
    count = 0
    if ir.get("review"):
        return count
    for page in ir["pages"]:
        lookup = {s["id"]: s for s in page.get("source", [])}
        for section in page["sections"]:
            for col in section["columns"]:
                for table in _tables(col["blocks"]):
                    for cell in table["cells"]:
                        cell.pop("script_ranges", None)
                        marks = _marks(cell, lookup)
                        if marks:
                            cell["script_ranges"] = marks
                            count += 1
    return count


def table_runs(cell):
    """Emit contiguous, nonoverlapping slices, leaving all whitespace in place."""
    text = cell["text"]
    cursor = 0
    for mark in cell.get("script_ranges", ()):
        a, b, pos = mark["start"], mark["end"], mark["pos"]
        if not cursor <= a < b <= len(text) or pos not in (-1, 1):
            raise ValueError("Invalid script range in table")
        if cursor < a:
            yield text[cursor:a], 0
        yield text[a:b], pos
        cursor = b
    if cursor < len(text) or not text:
        yield text[cursor:], 0

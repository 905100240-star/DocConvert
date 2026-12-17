"""Explicit scan corrections, kept separate from raw OCR and never activated by name."""

from .parse import inside, rounded


def reviewed_scan(page, spans, hints):
    image = max(page.get_image_info(), key=lambda i: i["width"] * i["height"])
    x, y, u, v = image["bbox"]
    out = []
    used = set()
    # Review coordinates refer to 1000 px width per logical sheet.
    for i, col in enumerate(hints["review_columns"]):
        left = x + (u - x) * i / len(hints["review_columns"])
        width = (u - x) / len(hints["review_columns"])
        unit = width / 1000
        sy = (v - y) / col["height"]

        def box(rect):
            a, b, c, d = rect
            return rounded((left + a * unit, y + b * sy, left + c * unit, y + d * sy))

        def block(item):
            if isinstance(item, str):
                item = {"text": item}
            if "crop" in item:
                a, b, c, d = item["crop"]
                if (c - a) * (d - b) > 0.10 * 1000 * col["height"]:
                    raise ValueError("Only isolated diagrams may be cropped")
                return dict(
                    kind="figure",
                    box=box(item["crop"]),
                    width=item["width"],
                    alt=item["alt"],
                    ids=[],
                )
            if "rows" in item:
                rows = [
                    [
                        [block(t) for t in (cell if isinstance(cell, list) else [cell])]
                        for cell in row
                    ]
                    for row in item["rows"]
                ]
                if any(len(row) != len(item["widths"]) for row in rows):
                    raise ValueError("Bad reviewed grid")
                return dict(
                    kind="panel",
                    widths=item["widths"],
                    border=item.get("border", False),
                    rows=rows,
                )
            if item["text"].count("$") % 2:
                raise ValueError("Unpaired math marker")
            return (
                dict(
                    kind="p",
                    markup=True,
                    size=col["size"],
                    leading=col["leading"],
                    before=0,
                    **{
                        k: v
                        for k, v in item.items()
                        if k not in ("size", "leading", "before")
                    },
                )
                | item
            )

        blocks = []
        start = 0
        for end, items in col["zones"]:
            if not start < end <= col["height"]:
                raise ValueError("Review zones must be strictly ordered")
            region = box([0, start, 1000, end])
            refs = [s["id"] for s in spans if inside(s, region)]
            used.update(refs)
            for item in items:
                blocks.append(
                    block(item) | dict(review_box=region, ocr_candidates=refs)
                )
            start = end
        if start != col["height"]:
            raise ValueError("Incomplete scan review")
        out.append(dict(width=col["width"], blocks=blocks))
    left, top, right, bottom = hints["margins"]
    if (
        abs(
            sum(c["width"] for c in out)
            + left
            + right
            + (len(out) - 1) * hints["gap"]
            - page.rect.width
        )
        > 1
    ):
        raise ValueError("Invalid column budget")
    return dict(
        number=page.number + 1,
        width=page.rect.width,
        height=page.rect.height,
        margins=hints["margins"],
        sections=[dict(columns=out, gap=hints["gap"])],
        footer=hints["footer"],
        source=spans,
        scan=True,
        reviewed=True,
        scale=hints.get("scale", [1, 1]),
        outside_review=[s["id"] for s in spans if s["id"] not in used],
    )

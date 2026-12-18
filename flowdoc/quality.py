"""Validate the file actually written. Optional local layout search with a finite budget."""

import os
import re
import shutil
import subprocess
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf as fitz
from docx.oxml.ns import qn
from lxml import etree as ET

from .write import column_flow, compile_doc
from .table_verify import verify_data_tables
from .dual_axis import safe_axes, refine


def flatten(blocks):
    for b in blocks:
        if b["kind"] == "panel":
            for row in b["rows"]:
                for items in row:
                    yield from flatten(items)
        else:
            yield b


def page_blocks(page):
    for section in page["sections"]:
        for column in section["columns"]:
            yield from flatten(column["blocks"])


def pieces(block):
    k = block["kind"]
    if k == "p":
        for r in block.get("runs", [block]):
            if r.get("icon"):
                yield "image", ""
                continue
            if r.get("expr"):
                yield "math", r["expr"].removesuffix("=")
                if r["expr"].endswith("="):
                    yield "text", "="
                continue
            for i, t in enumerate(
                r["text"].split("$") if block.get("markup") else [r["text"]]
            ):
                if i % 2:
                    yield "math", t.rstrip("=") if t.endswith("=") else t
                    if t.endswith("="):
                        yield "text", "="
                elif t:
                    yield "text", t
    elif k == "table":
        for c in block["cells"]:
            if c.get("expr"):
                yield "math", c["expr"]
            else:
                yield "text", c["text"]
    elif k == "math":
        yield "math", block["expr"]
    elif k == "figure":
        if block.get("choice"):
            yield "text", block["choice"]["text"]
        yield "image", ""


def compact(s):
    return "".join(s.split())


def math_symbols(expr):
    text = re.sub(r"\[([^\[\]/]+)/([^\[\]/]+)\]", r"\1\2", expr)
    return compact(re.sub(r"[_^]\{([^{}]+)\}", r"\1", text))


def ordered_body(ir):
    """XML serializes cells by row and column, even when detections arrive by column."""
    for page in ir["pages"]:
        for section in page["sections"]:
            for column in section["columns"]:
                for block in flatten(column_flow(ir, page, column)):
                    if block["kind"] == "table":
                        block = dict(
                            block,
                            cells=sorted(
                                block["cells"], key=lambda c: (c["r"], c["c"])
                            ),
                        )
                    for kind, value in pieces(block):
                        yield math_symbols(value) if kind == "math" else compact(value)


def inspect_docx(path, ir):
    expected = Counter()
    math = []
    expressions = []
    choice_texts = Counter()
    slots = Counter()
    systems = Counter()
    images = 0
    table_count = 0
    evidence = 0
    graphic_labels = 0
    for page in ir["pages"]:
        source = {s["id"]: s["text"].replace("\u00ad", "-") for s in page["source"]}
        layers = page.get("scan_layers", [])
        for layer in layers:
            letters = compact("".join(source[k] for k in layer["ids"]))
            if layer["kind"] in ("seal", "ink") and letters != compact(layer["alt"]):
                raise ValueError("Source stamp transcription changed")
            images += 1
            graphic_labels += len(letters)
            evidence += len(letters)
        if page.get("aligned"):
            located = Counter(
                sid for b in page_blocks(page) for sid in b.get("ids", [])
            )
            located.update(page.get("header_ids", []))
            located.update(page.get("footer_ids", []))
            located.update(k for layer in layers for k in layer["ids"])
            if located != Counter(s["id"] for s in page["source"]):
                raise ValueError(
                    f"Source span lost or duplicated during reflow on page {page['number']}"
                )
        if not page.get("reviewed"):
            before = compact(
                "".join(
                    source[k] for k in page["footer_ids"] + page.get("header_ids", [])
                )
            )
            after = compact(page["footer"] + page.get("header", ""))
            if Counter(before) != Counter(after):
                raise ValueError("Header or footer content changed")
            evidence += len(before)
        expected.update(compact(page["footer"] + page.get("header", "")))
        for b in page_blocks(page):
            if not page.get("reviewed"):
                raw = compact("".join(source[k] for k in b["ids"]))
                if b["kind"] == "figure":
                    choice = b.get("choice")
                    if choice and (
                        choice["id"] not in b["ids"]
                        or source[choice["id"]] != choice["text"]
                    ):
                        raise ValueError("Diagram option changed")
                    n = len(compact(choice["text"])) if choice else 0
                    evidence += n
                    graphic_labels += len(raw) - n
                else:
                    edited = compact(
                        "".join(
                            math_symbols(t) if k == "math" else t for k, t in pieces(b)
                        )
                    )
                    if Counter(raw) != Counter(edited):
                        raise ValueError(
                            f"Source text changed on page {page['number']} in {b['kind']}"
                        )
                    evidence += len(raw)
            if b["kind"] == "table":
                table_count += 1
            if b["kind"] == "p":
                for run in b.get("runs", []):
                    if run.get("system"):
                        systems[tuple(math_symbols(v) for v in run["system"])] += 1
            if b["kind"] == "figure" and b.get("choice"):
                choice_texts[compact(b["choice"]["text"])] += 1
            for kind, text in pieces(b):
                if kind == "text":
                    expected.update(compact(text))
                if kind == "math":
                    expressions.append(text)
                    math.append(math_symbols(text))
                    slots.update(re.findall(r"\(▲\)([①-⑳])", text))
                if kind == "image":
                    images += 1
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise IOError("Corrupt OPC package")
        roots = [
            ET.fromstring(z.read(f))
            for f in z.namelist()
            if re.fullmatch(r"word/(document|footer\d+|header\d+)\.xml", f)
        ]

        def nodes(tag):
            return [node for root in roots for node in root.iter(qn(tag))]

        from .scan_layers import verify_layers

        verify_layers(z, roots, ir)
        if nodes("w:txbxContent") or nodes("w:vanish"):
            raise ValueError("Floating or hidden content in DOCX")
        text = compact("".join(t.text or "" for t in nodes("w:t")))
        if Counter(text) != expected:
            raise ValueError("IR and DOCX text counts differ")
        actual = [
            compact("".join(t.text or "" for t in n.iter(qn("m:t"))))
            for n in nodes("m:oMath")
        ]
        if Counter(actual) != Counter(math):
            raise ValueError("IR and DOCX equations differ")
        from .math_structure import verify_bases

        grouped = verify_bases(nodes("m:oMath"), expressions)
        if images != len(nodes("w:drawing")):
            raise ValueError("IR and DOCX drawings differ")
        body = next(root for root in roots if root.tag == qn("w:document"))
        validated_tables = verify_data_tables(ir, body)
        names = {qn("w:t"), qn("m:t")}
        sequence = compact("".join(n.text or "" for n in body.iter() if n.tag in names))
        if sequence != "".join(ordered_body(ir)):
            raise ValueError(
                "DOCX body order differs from the planned text and formulas"
            )
        actual_slots = Counter()
        for low in nodes("m:limLow"):
            bar = low.find(qn("m:e") + "/" + qn("m:bar"))
            number = low.find(qn("m:lim"))
            if bar is None or number is None:
                raise ValueError("Incomplete answer placeholder")
            actual_slots.update(compact("".join(number.itertext())))
        if slots != actual_slots:
            raise ValueError("Answer labels changed during export")
        actual_systems = Counter()
        for arr in nodes("m:eqArr"):
            brace = arr.getparent().getparent().find(qn("m:dPr") + "/" + qn("m:begChr"))
            if brace is None or brace.get(qn("m:val")) != "{":
                raise ValueError("Missing equation brace")
            actual_systems[
                tuple(
                    compact("".join(t.text or "" for t in row.iter(qn("m:t"))))
                    for row in arr.findall(qn("m:e"))
                )
            ] += 1
        if actual_systems != systems:
            raise ValueError("Equation rows changed during export")
        if choice_texts:
            paired = Counter(
                compact("".join(t.text or "" for t in p.iter(qn("w:t"))))
                for p in nodes("w:p")
                if p.find(".//" + qn("w:drawing")) is not None
            )
            if choice_texts - paired:
                raise ValueError("Detached diagram label")
        if len(nodes("w:tbl")) < table_count:
            raise ValueError("Missing native table")
        return dict(
            text_chars=len(text),
            paragraphs=len(nodes("w:p")),
            tables=len(nodes("w:tbl")),
            source_tables=table_count,
            validated_tables=validated_tables,
            coverage_pages=sum("coverage" in p for p in ir["pages"]),
            coverage_review=[
                p["number"]
                for p in ir["pages"]
                if p.get("coverage", {}).get("unresolved")
            ],
            figures=images,
            source_stamps=sum(
                l["kind"] == "seal"
                for p in ir["pages"]
                for l in p.get("scan_layers", [])
            ),
            source_layers=dict(
                Counter(
                    l["kind"] for p in ir["pages"] for l in p.get("scan_layers", [])
                )
            ),
            math=len(math),
            compound_scripts=grouped,
            numbered_slots=slots.total(),
            equation_systems=systems.total(),
            paired_diagrams=choice_texts.total(),
            textboxes=0,
            logical_paragraphs=sum(
                b.get("method") == "logical_paragraph"
                for p in ir["pages"]
                for b in page_blocks(p)
            ),
            diagram_text_rows=sum(
                b.get("method") == "figure_labels"
                for p in ir["pages"]
                for b in page_blocks(p)
            ),
            inline_icons=sum(
                bool(r.get("icon"))
                for p in ir["pages"]
                for b in page_blocks(p)
                for r in b.get("runs", [])
            ),
            det6_pages=sum("det6_regions" in p for p in ir["pages"]),
            det6_regions=sum(p.get("det6_regions", 0) for p in ir["pages"]),
            verified_math=sum(
                bool(
                    s.get("method") == "verified_math"
                    or s.get("sign_checks")
                    or s.get("math_evidence")
                    or s.get("row_votes")
                )
                for p in ir["pages"]
                for s in p["source"]
            ),
            recovered_lines=sum(
                s.get("method")
                in (
                    "answer_line",
                    "uncovered_line",
                    "det6_line",
                    "det6_bridge",
                    "form_symbols",
                )
                for p in ir["pages"]
                for s in p["source"]
            ),
            checked_source_chars=evidence,
            inline_tokens=sum(
                p.get("evidence", {}).get("inline_tokens", {}).get("accepted", 0)
                for p in ir["pages"]
            ),
            confirmed_cells=sum(
                t["code"] == "cell_value_consensus" for t in ir.get("issues", [])
            ),
            review_regions=sum(
                len(p.get("coverage", {}).get("details", [])) for p in ir["pages"]
            ),
            graphic_label_chars=graphic_labels,
            recovered_glyphs=sum(
                bool(s.get("recovered")) for p in ir["pages"] for s in p["source"]
            ),
            ir_readback="ok",
            ordered_body="ok",
            observed_spans=sum(
                len(p.get("evidence", {}).get("extracted", {})) for p in ir["pages"]
            ),
        )


def locate_office():
    for file in (
        os.environ.get("FLOWDOC_SOFFICE"),
        shutil.which("soffice.com"),
        shutil.which("soffice"),
        r"D:\LibreOffice\program\soffice.com",
        r"C:\Program Files\LibreOffice\program\soffice.com",
    ):
        if file and Path(file).is_file():
            return file
    raise FileNotFoundError(
        "Set FLOWDOC_SOFFICE to the installed LibreOffice executable for --fit"
    )


def comparable(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def anchors(ir):
    owners = defaultdict(set)
    for i, p in enumerate(ir["pages"]):
        for b in page_blocks(p):
            for kind, val in pieces(b):
                if kind != "text":
                    continue
                text = comparable(val)
                for k in range(0, len(text) - 6, 7):
                    owners[text[k : k + 7]].add(i)
    return {
        key: next(iter(values)) for key, values in owners.items() if len(values) == 1
    }


def render(path, index, office):
    if office == "word":
        from .word_render import render_word

        render_word(path)
    else:
        render_libreoffice(path, office)
    return pagination(path.with_suffix(".pdf"), index)


def render_libreoffice(path, office):
    tmp = path.parent
    profile = (tmp / "lo").resolve().as_uri()
    cmd = [
        office,
        "-env:UserInstallation=" + profile,
        "--headless",
        "--norestore",
        "--convert-to",
        "pdf",
        "--outdir",
        str(tmp.resolve()),
        str(path.resolve()),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def pagination(path, index):
    locations = defaultdict(set)
    seen = set()
    with fitz.open(path) as pdf:
        for j, page in enumerate(pdf):
            text = comparable(page.get_text())
            votes = Counter()
            for k in range(len(text) - 6):
                key = text[k : k + 7]
                if key in index and key not in seen:
                    votes[index[key]] += 1
                    seen.add(key)
            if votes:
                locations[votes.most_common(1)[0][0]].add(j)
        return dict(
            pages=len(pdf),
            matched_anchors=len(seen),
            spill=[i + 1 for i, places in locations.items() if len(places) > 1],
        )


def fit_pages(pdf, ir, path, *, word=False):
    """Keep the original when compacting doesn't fix a spill or loses anchor coverage."""
    office = "word" if word else locate_office()
    ir["renderer"] = "Microsoft Word" if word else "LibreOffice"
    index = anchors(ir)
    best = render(path, index, office)
    n = len(ir["pages"])
    history = [dict(best, scale=1.0)]
    ir["renders"] = history
    selected = path
    scales = {}
    for factor in (0.94, 0.88):
        if best["pages"] <= n:
            break
        # When no unique text could localize a spill, try a document-wide candidate.
        change = best["spill"] or list(range(1, n + 1))
        trial = dict(scales)
        for k in change:
            a, b = ir["pages"][k - 1]["scale"]
            trial[k - 1] = [round(a * factor, 4), round(b * factor**1.5, 4)]
        folder = path.parent / str(factor)
        folder.mkdir()
        other = folder / path.name
        compile_doc(pdf, ir, other, trial)
        inspect_docx(other, ir)
        result = render(other, index, office)
        history.append(dict(result, scale=factor, changed=change))
        if (
            n <= result["pages"] < best["pages"]
            and result["matched_anchors"] >= best["matched_anchors"]
        ):
            best = result
            selected = other
            scales = trial
    for i, scale in scales.items():
        ir["pages"][i]["scale"] = scale
    if best["pages"] == n and any(pg.get("aligned") for pg in ir["pages"]):
        from .placement import refine_spacing, remaining_space, scan_errors

        with fitz.open(selected.with_suffix(".pdf")) as rendered:
            errors = scan_errors(ir, rendered)
            clearance = remaining_space(ir, rendered)
        for iteration in range(2):
            if (
                not errors
                or sum(abs(v[1]) for v in errors.values()) / len(errors) < 2.5
            ):
                break
            changes = refine_spacing(ir, errors, clearance)
            if not changes:
                break
            saved = {(k, key): ir["pages"][k]["spacing"][key] for k, key in changes}
            for (k, key), value in changes.items():
                ir["pages"][k]["spacing"][key] = value
            folder = path.parent / f"positions{iteration}"
            folder.mkdir()
            other = folder / path.name
            compile_doc(pdf, ir, other)
            inspect_docx(other, ir)
            result = render(other, index, office)
            with fitz.open(other.with_suffix(".pdf")) as candidate:
                trial_errors = scan_errors(ir, candidate)
                trial_clearance = remaining_space(ir, candidate) if trial_errors else {}
            common = errors.keys() & trial_errors.keys()

            def deviation(values):
                return (
                    round(
                        float(sum(abs(values[i][1]) for i in common)) / len(common), 2
                    )
                    if common
                    else None
                )

            accepted = (
                result["pages"] == n
                and result["matched_anchors"] >= best["matched_anchors"]
                and safe_axes(errors, trial_errors)
                and set(result["spill"]) <= set(best["spill"])
                and deviation(trial_errors) < deviation(errors) - 0.25
            )
            history.append(
                dict(
                    result,
                    stage="alignment",
                    anchors=len(common),
                    before_pt=deviation(errors),
                    after_pt=deviation(trial_errors),
                    accepted=accepted,
                )
            )
            if not accepted:
                for (k, key), value in saved.items():
                    ir["pages"][k]["spacing"][key] = value
                if result["pages"] > n and not iteration:
                    clearance = {k: v * 0.5 for k, v in clearance.items()}
                    continue
                break
            best = result
            errors = trial_errors
            clearance = trial_clearance
            selected = other
    if best["pages"] == n and any(p.get("aligned") for p in ir["pages"]):
        from .wrap import fit_wraps

        selected, best = fit_wraps(
            pdf, ir, path, selected, best, history, index, office
        )
    if best["pages"] == n:
        selected, best = refine(pdf, ir, path, selected, best, history, index, office)
        from .scan_wrap import recover_wraps

        selected, best = recover_wraps(
            pdf, ir, path, selected, best, history, index, office
        )
        from .scan_width import calibrate_widths

        selected, best = calibrate_widths(
            pdf, ir, path, selected, best, history, index, office
        )
        from .native_spacing import calibrate_native

        selected, best = calibrate_native(
            pdf, ir, path, selected, best, history, index, office
        )
    if any(
        l["kind"] == "watermark" for p in ir["pages"] for l in p.get("scan_layers", [])
    ):
        from .visible_layers import check_visibility

        check_visibility(ir, selected, selected.with_suffix(".pdf"))
    if selected != path:
        os.replace(selected, path)
    ir["quality"]["rendered_pages"] = best["pages"]
    if best["pages"] != n:
        ir["issues"].append(
            dict(
                code="pagination", expected=n, actual=best["pages"], spill=best["spill"]
            )
        )

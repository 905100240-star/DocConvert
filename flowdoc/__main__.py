"""Convert one local PDF. Optional reviewed annotations must match the original SHA-256."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import pymupdf as fitz

from .algebra_regions import algebra_regions
from .answers import recover_answers
from .coverage import audit_page
from .content_guard import account, inventory
from .native_recovery import recover_native
from .detector6 import detect, supplement
from .evidence import checkpoint, observe
from .fraction_check import check_fractions
from .inference import ROOT, Specialists
from .inline import recover_inline
from .layout import DEFAULT, Layout
from .markers import recover_text_markers
from .math_scan import recover_math
from .mixed_detect import recover_mixed
from .mixed_powers import recover_powers
from .parse import LocalOCR, digest, extract
from .pdf_layers import separate
from .plan import plan
from .quality import fit_pages, inspect_docx
from .rescan import signed_decimals, text_pass
from .review import reviewed_scan
from .document_context import finalize
from .scan_math_regions import refine_math
from .scan_regions import margin_pass
from .stacked_math import recover as recover_stacked
from .verify_math import verify_expressions
from .worked_math import recover_worked
from .write import compile_doc


def json_scalar(value):
    """Normalize inferred numeric scalars only. Never stringify invalid IR objects."""
    import numpy as np

    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Unsupported IR object: {type(value).__name__}")


def build(
    pdf,
    path,
    profile=None,
    cache=None,
    use_layout=True,
    specialists=True,
    *,
    unirec=False,
    paddle_vl=False,
):
    hints = json.loads(Path(profile).read_text("utf8")) if profile else {}
    sha = digest(path)
    if profile and hints.get("sha256") != sha:
        raise ValueError("Review belongs to a different PDF")
    ocr = LocalOCR(cache)
    detector = Layout() if use_layout and not profile and DEFAULT.is_file() else None
    models = Specialists() if specialists and detector else None
    extra = None
    advisor = None
    if unirec or paddle_vl:
        if models is None:
            raise ValueError(
                "UniRec requires automatic mode, layout and scan specialists"
            )
        from .unirec import UniRec
        from .unirec_math import recover as recover_unirec

        extra = UniRec()
        if paddle_vl:
            from .vl_math import ScanAdvisor

            advisor = ScanAdvisor()
    issues = []
    if use_layout and not profile and detector is None:
        issues.append(dict(code="layout_missing"))
    pages = []
    for i, p in enumerate(pdf):
        if p.rotation:
            p.remove_rotation()
        overlays = []
        if not profile:
            p, scratch, overlays, _ = separate(p)
        layout = detector.detect(p) if detector else []
        regions = None
        has_det6 = models is not None and (ROOT / "det6/inference.onnx").is_file()

        def rescue(items):
            nonlocal regions
            regions = detect(p, models)
            supplement(p, items, layout, models, issues, regions, rescue=True)

        source_regions = inventory(p, layout) if models else []
        # A standalone machine-readable symbol has no editable body. Check
        # its source pixels before sending the finder patterns to OCR.
        from .scan_codes import discover
        from .parse import overlap

        isolated_codes = []
        if not profile and not p.get_text().strip() and p.get_images():
            isolated_codes = [
                r for r in discover(p, [], layout) if overlap(p.rect, r) > 0.5
            ]
        if isolated_codes:
            spans, images, scan = [], [], True
        else:
            spans, images, scan = extract(
                p, ocr, issues, layout, rescue if has_det6 else None
            )
        trace = None
        if models and not isolated_codes:
            raw = observe(spans)
            trace = dict(extracted=raw, current=raw, changes=[])
            recover_native(p, spans, layout, models, issues)
            checkpoint(trace, "native", spans)
            text_pass(p, layout, spans, models, issues)
            if scan:
                signed_decimals(p, spans, models, issues)
                checkpoint(trace, "text", spans)
                margin_pass(p, layout, spans, models, issues)
                recover_answers(p, layout, spans, models, issues)
                recover_text_markers(p, spans, layout, models, issues)
                recover_worked(p, layout, spans, models, issues)
                recover_math(p, layout, spans, models, issues)
                recover_inline(p, layout, spans, models, issues)
                refine_math(p, layout, spans, models, issues)
                recover_powers(p, spans, models, issues)
                verify_expressions(p, spans, layout, models, issues)
                audit_page(p, spans, layout, models, issues)
                checkpoint(trace, "region_models", spans)
                if has_det6:
                    if regions is None:
                        regions = detect(p, models)
                    check_fractions(p, spans, regions, models, issues)
                    algebra_regions(p, spans, layout, models, issues, regions)
                    recover_mixed(p, spans, layout, models, issues, regions)
                    supplement(p, spans, layout, models, issues, regions)
                else:
                    issues.append(dict(code="detector_missing", page=i + 1))
                checkpoint(trace, "detection", spans)
                if extra is not None:
                    recover_unirec(p, spans, layout, extra, models, issues)
                    checkpoint(trace, "unirec", spans)
                    if advisor is not None:
                        advisor.apply(p, spans, layout, models, extra, issues)
                        checkpoint(trace, "paddle_vl", spans)
                recover_stacked(p, spans, layout, models, issues)
                checkpoint(trace, "stacked_math", spans)
                from .scan_blanks import recover as recover_blanks

                recover_blanks(p, spans, layout, issues)
                checkpoint(trace, "scan_blanks", spans)
                from .inline_tokens import recover_inline_tokens

                trace["inline_tokens"] = recover_inline_tokens(
                    p, layout, spans, models, issues, extra, advisor=advisor
                )
                checkpoint(trace, "inline_tokens", spans)
            else:
                checkpoint(trace, "text", spans)
        ph = {**hints.get("defaults", {}), **hints.get("pages", {}).get(str(i + 1), {})}
        if "review_columns" in ph:
            if not scan:
                raise ValueError("Region transcription requires a scan")
            page = reviewed_scan(p, spans, ph)
        else:
            page = plan(
                p,
                spans,
                images,
                scan,
                ph,
                issues,
                layout,
                models,
                isolated_codes=isolated_codes,
                ocr=ocr,
            )
        if trace is not None:
            checkpoint(trace, "layout", spans)
            trace.pop("current")
            page["evidence"] = trace
        page["layout"] = layout
        if overlays:
            page.setdefault("scan_layers", []).extend(overlays)
            issues.append(
                dict(code="pdf_appearance", page=i + 1, objects=len(overlays))
            )
        if models:
            account(p, page, source_regions, issues, detections=regions or ())
        if regions is not None:
            page["det6_regions"] = len(regions)
        pages.append(page)
    if extra is not None:
        models.calls["unirec/unirec_encoder.onnx"] = extra.calls
        models.calls["unirec/unirec_decoder.onnx"] = extra.steps
    if advisor is not None:
        models.calls["paddle_vl18/regions"] = len(advisor.logs)
    return dict(
        **({"paddle_vl": advisor.summary()} if advisor is not None else {}),
        schema="flowdoc/1",
        specialist_calls=models.calls if models else {},
        sha256=sha,
        review=digest(profile) if profile else None,
        pages=pages,
        issues=issues,
    )


def convert(
    path,
    out,
    profile=None,
    cache=None,
    ir_path=None,
    use_layout=True,
    fit=False,
    specialists=True,
    *,
    unirec=False,
    paddle_vl=False,
):
    path, out = Path(path), Path(out)
    targets = [Path(v).resolve() for v in (path, out, profile, ir_path) if v]
    if len(set(targets)) != len(targets) or (
        ir_path and Path(ir_path).suffix.lower() != ".json"
    ):
        raise ValueError("PDF, DOCX, review and IR JSON paths must be distinct")
    if out.suffix.lower() != ".docx" or path.resolve() == out.resolve():
        raise ValueError("Choose a separate DOCX output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(path) as pdf, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        if pdf.needs_pass or not pdf.is_pdf or not len(pdf):
            raise ValueError("Expected a nonempty unlocked PDF")
        ir = build(
            pdf,
            path,
            profile,
            cache,
            use_layout,
            specialists,
            unirec=unirec,
            paddle_vl=paddle_vl,
        )
        finalize(ir, pdf, measured=bool(fit))
        test = Path(tmp) / out.name
        compile_doc(pdf, ir, test)
        ir["quality"] = inspect_docx(test, ir)
        if fit:
            fit_pages(pdf, ir, test, word=fit == "word")
        if ir_path:
            ir_path = Path(ir_path)
            ir_path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=ir_path.parent) as stage:
                draft = Path(stage) / ir_path.name
                draft.write_text(
                    json.dumps(
                        ir,
                        ensure_ascii=False,
                        indent=1,
                        default=json_scalar,
                        allow_nan=False,
                    ),
                    "utf8",
                )
                os.replace(draft, ir_path)
        os.replace(test, out)
    return ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("docx", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--ir", type=Path)
    parser.add_argument("--no-layout", action="store_true")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Skip scan and cell specialists for comparison",
    )
    parser.add_argument(
        "--unirec",
        action="store_true",
        help="Cross-check uncertain scan mathematics with local UniRec ONNX",
    )
    parser.add_argument(
        "--paddle-vl",
        action="store_true",
        help="Use UniRec and local PaddleOCR-VL-1.8 on unresolved scan regions",
    )
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--fit-word",
        action="store_true",
        help="Check pagination with the local Microsoft Word desktop application",
    )
    checks.add_argument(
        "--fit",
        action="store_true",
        help="Check pagination and refine scan positions using local LibreOffice",
    )
    args = parser.parse_args()
    result = convert(
        args.pdf,
        args.docx,
        args.review,
        args.cache,
        args.ir,
        not args.no_layout,
        "word" if args.fit_word else args.fit,
        not args.baseline,
        unirec=args.unirec,
        paddle_vl=args.paddle_vl,
    )
    from collections import Counter

    print(
        json.dumps(
            dict(
                pages=len(result["pages"]),
                quality=result["quality"],
                **(
                    {
                        "paddle_vl": {
                            k: v
                            for k, v in result["paddle_vl"].items()
                            if k != "regions"
                        }
                    }
                    if "paddle_vl" in result
                    else {}
                ),
                issues=Counter(item["code"] for item in result["issues"]),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

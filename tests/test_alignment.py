"""Scan alignment geometry, pagination safeguards and evidence matching."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pymupdf as fitz

from flowdoc.placement import image_offsets, refine_spacing, remaining_space
from flowdoc.plan import para
from flowdoc.quality import fit_pages
from flowdoc.scan_alignment import (
    align_scans,
    content,
    gaps,
    include_labels,
    line_style,
    snap,
    split_line,
)
from flowdoc.write import picture


def column():
    return dict(
        left=24,
        width=280,
        blocks=[
            dict(
                kind="p",
                box=[24, y, 80, y + 10],
                size=10,
                leading=11,
                lines=1,
                runs=[dict(text="正文")],
            )
            for y in [25, 180, 240]
        ],
    )


def example():
    return dict(
        aligned=True,
        scale=[1, 1],
        width=340,
        height=320,
        margins=[24] * 4,
        spacing={f"0.0.{i}": 10 for i in range(3)},
        sections=[dict(columns=[column()])],
    )


class ScanAlignmentTest(unittest.TestCase):
    def test_formula_cell_explicitly_aligns_display_only(self):
        import docx
        from docx.oxml.ns import qn

        from flowdoc.write import emit

        document = docx.Document()
        for text in ("1+2", "1+2="):
            b = dict(kind="p", role="body", size=10, runs=[dict(text=text, expr=text)])
            emit(document, None, b, 230, 1, 1, 0, align_math=True)
        p, q = document.paragraphs
        self.assertEqual(
            p._p.xpath("./m:oMathPara/m:oMathParaPr/m:jc")[0].get(qn("m:val")), "left"
        )
        self.assertEqual(len(p._p.xpath("./m:oMathPara/m:oMath")), 1)
        self.assertEqual(q.text, "=")
        self.assertEqual(len(q._p.xpath("./m:oMath")), 1)

    def test_word_is_optional_and_does_not_require_libreoffice(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("flowdoc.quality.locate_office", side_effect=AssertionError),
            patch("flowdoc.quality.anchors"),
            patch(
                "flowdoc.quality.render",
                return_value=dict(pages=1, matched_anchors=2, spill=[]),
            ) as render,
        ):
            ir = dict(pages=[dict(scan=False)], quality={})
            fit_pages(None, ir, Path(tmp) / "draft.docx", word=True)
            self.assertEqual(render.call_args.args[-1], "word")
            self.assertEqual(ir["renderer"], "Microsoft Word")

    def test_word_command_keeps_path_out_of_script(self):
        from flowdoc.word_render import render_word

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("flowdoc.word_render.available", return_value=True),
            patch("flowdoc.word_render.subprocess.CREATE_NO_WINDOW", 0, create=True),
            patch("flowdoc.word_render.subprocess.run") as run,
        ):
            target = Path(tmp) / "测 $a & ()'.docx"
            run.side_effect = lambda *args, **kwargs: target.with_suffix(".pdf").touch()
            render_word(target)
            self.assertNotIn(target.name, run.call_args.args[0][-1])
            self.assertEqual(
                run.call_args.kwargs["env"]["FLOWDOC_RENDER_INPUT"],
                str(target.resolve()),
            )

    def test_clip_extends_for_owned_labels_but_not_adjacent_text(self):
        b = dict(
            kind="figure",
            box=[50, 20, 90, 50],
            ids=["caption", "choice"],
            choice={"id": "choice"},
        )
        include_labels(
            b,
            {
                "caption": dict(box=[43, 40, 61, 52]),
                "choice": dict(box=[41, 20, 54, 33]),
            },
            example(),
        )
        self.assertLess(b["box"][0], 43)
        self.assertGreater(b["box"][3], 52)
        with fitz.open() as f:
            page = f.new_page(width=120, height=100)
            page.draw_rect(page.rect, fill=(0, 0, 0))
            px = fitz.Pixmap(picture(page, b["box"], b["clip_parts"]).getvalue())
            self.assertEqual(px.pixel(10, 12), (255, 255, 255))
            self.assertEqual(px.pixel(10, 72), (0, 0, 0))
            self.assertEqual(px.pixel(48, 12), (0, 0, 0))

    def test_cluster_does_not_chain_indents(self):
        self.assertEqual(
            snap([27, 24, 30, 50], 4), {24: 25.5, 27: 25.5, 30: 30, 50: 50}
        )

    def test_tabs_recover_joined_choices_without_editing_text(self):
        for labels in (["A.甲", "B.乙", "C.丙", "D.丁"], ["A.甲", "B.乙", "C.丙 D.丁"]):
            with self.subTest(labels=labels):
                spans = [
                    dict(
                        id=i,
                        box=[x, 20, x + 21, 30],
                        text=t,
                        size=10,
                        source="ocr",
                        y=26,
                        vertical=False,
                    )
                    for i, (x, t) in enumerate(zip((36, 98, 160, 222), labels))
                ]
                b = para([spans], 280, 24, 10)
                b = split_line(b, dict(enumerate(spans)), 10, 280)
                line_style(b, 24, 280, 10, 1)
                self.assertEqual(content(b), "A.甲\tB.乙\tC.丙\tD.丁")
                self.assertEqual(b["tabs"], [74, 136, 198])
                self.assertEqual(b["offset"], 12)

    def test_answer_space_is_preserved_within_bounds(self):
        blocks = column()["blocks"]
        self.assertGreater(gaps(blocks, 1, 1, 25, 300)[1], 140)
        tight = gaps(blocks, 1, 1, 25, 90)
        self.assertGreaterEqual(min(tight), 0)
        self.assertLessEqual(sum(tight) + 33, 65.01)

    def test_repeated_image_dimensions_are_ambiguous(self):
        page = example()
        page["sections"][0]["columns"][0]["blocks"] = [
            dict(kind="figure", box=[25, 30, 65, 50]),
            dict(kind="figure", box=[80, 30, 120, 50]),
        ]
        rendered = Mock()
        rendered.get_image_info.return_value = [
            dict(width=120, height=60, bbox=[24, 31, 64, 51])
        ]
        self.assertFalse(image_offsets(page, rendered))
        page["sections"][0]["columns"][0]["blocks"].pop()
        self.assertEqual(list(image_offsets(page, rendered).values()), [(-1, 1)])

    def test_footer_does_not_eliminate_clearance(self):
        rendered = Mock()
        rendered.get_text.return_value = {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                dict(text="正文", bbox=[25, 180, 90, 200]),
                                dict(
                                    text="页码",
                                    bbox=[140, 300, 170, 312],
                                    color=0x665D56,
                                ),
                            ]
                        }
                    ]
                }
            ]
        }
        rendered.get_image_info.return_value = [dict(bbox=[25, 210, 85, 270])]
        self.assertEqual(
            remaining_space(dict(pages=[example()]), [rendered]), {(0, 0): 18}
        )

    def test_adjustment_is_bounded_and_nonnegative(self):
        for err in [40, -40]:
            changes = refine_spacing(
                dict(pages=[example()]),
                {(0, 0, i): (1, err) for i in range(3)},
                {(0, 0): 6},
            )
            self.assertTrue(changes)
            self.assertGreaterEqual(min(changes.values()), 0)
            self.assertLessEqual(sum(v - 10 for v in changes.values()), 6.01)
            self.assertNotIn((0, "0.0.0"), changes)

    def test_reviewed_and_native_pages_are_excluded(self):
        for scan, review in [(True, "reviewed"), (False, None)]:
            page = {"scan": scan}
            align_scans(dict(pages=[page], review=review, specialist_calls={"rec": 2}))
            self.assertEqual(page, {"scan": scan})

    def test_reject_lost_coverage_and_serialize_numpy_geometry(self):
        for hits in [18, 20]:
            with self.subTest(hits=hits), tempfile.TemporaryDirectory() as tmp:
                ir = {"pages": [example()], "quality": {}}
                target = Path(tmp) / "result.docx"
                target.write_bytes(b"original")
                trials = [
                    dict(pages=1, matched_anchors=h, spill=[]) for h in [20, hits]
                ]
                with (
                    patch("flowdoc.quality.locate_office"),
                    patch("flowdoc.quality.anchors"),
                    patch("flowdoc.quality.render", side_effect=trials),
                    patch(
                        "flowdoc.quality.compile_doc",
                        side_effect=lambda _, ir, p: p.write_bytes(b"new"),
                    ),
                    patch("flowdoc.quality.inspect_docx"),
                    patch("flowdoc.quality.fitz.open", return_value=nullcontext(None)),
                    patch(
                        "flowdoc.placement.scan_errors",
                        side_effect=[{0: (1, np.float64(i))} for i in [10, 1]],
                    ),
                    patch("flowdoc.placement.remaining_space", return_value={}),
                    patch(
                        "flowdoc.placement.refine_spacing",
                        return_value={(0, "0.0.1"): 3},
                    ),
                ):
                    fit_pages(None, ir, target)
                json.dumps(ir)
                self.assertEqual(
                    target.read_bytes(), b"original" if hits < 20 else b"new"
                )
                self.assertEqual(
                    ir["pages"][0]["spacing"]["0.0.1"], 10 if hits < 20 else 3
                )

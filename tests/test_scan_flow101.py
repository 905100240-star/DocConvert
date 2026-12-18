import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import docx
from docx.oxml.ns import qn
from flowdoc.placement import norm
from flowdoc.scan_alignment import restore_pitch
from flowdoc.scan_wrap import soft_wrap, recover_wraps
from flowdoc.scan_width import candidate, tracking, calibrate_widths
from flowdoc.write import emit


def example(size=10, offset=0):
    blocks = [
        dict(
            kind="p",
            size=size,
            leading=1.2 * size,
            box=[offset, size * (i * 2 + 2), offset + 12 * size, size * (i * 2 + 3)],
            ids=[str(i)],
            runs=[dict(text="Line of text")],
            align="left",
            role="body",
            lines=1,
        )
        for i in range(5)
    ]
    return dict(
        scan=True,
        aligned=True,
        number=1,
        height=20 * size,
        margins=[offset, 2 * size, 0, 3 * size],
        scale=[0.9, 0.8],
        spacing={f"0.0.{i}": 0 if not i else 0.8 * size for i in range(5)},
        sections=[dict(columns=[dict(left=offset, width=14 * size, blocks=blocks)])],
    )


def continuation(text):
    return dict(
        kind="p",
        ids=["a", "b"],
        first_ids=["a"],
        size=10,
        line_lengths=[10, 4],
        lines=2,
        runs=[dict(text=text)],
        method="logical_paragraph",
        line_boxes=[[10, 10, 110, 20], [10, 24, 57, 34]],
        box=[10, 10, 110, 34],
    )


class ScanFlowTests(unittest.TestCase):
    def test_unmeasured_line_pitch_scales_with_em(self):
        for em, shift in [(5, 841), (15, 0), (35, 100)]:
            pg = example(em, shift)
            restore_pitch(pg, (1, 1), em)
            self.assertEqual(pg["spacing"]["0.0.0"], 0)
            for i in range(1, 5):
                pitch = (
                    pg["spacing"][f"0.0.{i}"] * 0.8 + max(0.9 * 1.08, 0.8 * 1.2) * em
                )
                self.assertAlmostEqual(pitch, 2 * em, delta=0.01)

    def test_vertical_and_no_capacity_unchanged(self):
        for condition in ["vertical", "full", "override", "no_scale"]:
            pg = example()
            b = pg["sections"][0]["columns"][0]["blocks"][2]
            if condition == "vertical":
                b["method"] = "vertical_fallback"
            if condition == "override":
                b["before"] = 3
            if condition == "full":
                pg["height"] = 120
            if condition == "no_scale":
                pg["scale"] = [1, 1]
            old = deepcopy(pg)
            restore_pitch(pg, (1, 1), 10)
            self.assertEqual(pg, old)

    def test_columns_only_consume_available_room(self):
        pg = example()
        pg["height"] = 135
        cols = pg["sections"][0]["columns"]
        cols.append(deepcopy(cols[0]))
        pg["spacing"].update(
            {k.replace("0.0.", "0.1."): v for k, v in pg["spacing"].items()}
        )
        cols[1]["blocks"][0]["before"] = 1
        old = deepcopy(pg)
        restore_pitch(pg, (1, 1), 10)
        self.assertEqual(set(pg["pitch_restored"]), {"0"})
        self.assertLessEqual(
            pg["pitch_restored"]["0"], 135 - 40 - 20 - 5 * 9.72 - 4 * 6.4 + 0.01
        )
        for k, v in old["spacing"].items():
            if k.startswith("0.1."):
                self.assertEqual(pg["spacing"][k], v)

    def test_measured_wrap_retains_all_text(self):
        for raw in [
            "布局自动跨行核对完整保留后文",
            "alpha beta green",
            "αβγδ εζηθ ικλμ",
        ]:
            b = continuation(raw)
            count = (
                10
                if not raw.isascii() and " " not in raw
                else len(norm(raw.rsplit(" ", 1)[0]))
            )
            k = soft_wrap(b, norm(raw), [count], [count + 1])
            self.assertIsNotNone(k)
            b["wrap_at"] = k
            doc = docx.Document()
            emit(doc, None, b, 110, 1, 1, 0)
            self.assertEqual(len(doc.paragraphs), 1)
            self.assertEqual(doc.paragraphs[0].text.replace("\n", ""), raw)
            self.assertEqual(len(list(doc._element.iter(qn("w:br")))), 1)

    def test_never_split_word_number_or_mark(self):
        for raw in [
            "abcd123456789012",
            "résuméunknownword",
            "一起安排日程记录甲乙\u0301回复消息",
            "ابتثجحخدذرزسشصضط",
        ]:
            self.assertIsNone(soft_wrap(continuation(raw), norm(raw), [10], [11]))
        t = "布局自动跨行核对完整保留后文"
        b = continuation(t)
        for actual in ([9], [10], [], [12, 13]):
            self.assertIsNone(soft_wrap(b, norm(t), [10], actual))
        b["line_boxes"][1][1] = 16
        self.assertIsNone(soft_wrap(b, norm(t), [10], [11]))

    def test_width_preserves_words_and_rejects_special_runs(self):
        col = example()["sections"][0]["columns"][0]
        b = col["blocks"][0]
        self.assertIsNotNone(candidate(b, col, 1))
        for flag in ["expr", "pos", "icon", "underline", "shade"]:
            b["runs"][0][flag] = True
            self.assertIsNone(candidate(b, col, 1))
            del b["runs"][0][flag]
        for text in [
            "abc\tdefghij",
            "A\u0301 batch sample",
            "اختبار الاختبار",
            "before\nafter",
        ]:
            b["runs"][0]["text"] = text
            self.assertIsNone(candidate(b, col, 1))
        self.assertTrue(0 < tracking(({}, -22, 21, 12, 10, 90)) <= 10 / 8)
        self.assertIsNone(tracking(({}, -90, 80, 12, 10, 90)))
        self.assertIsNone(tracking(({}, -12, 2, 12, 10, 90)))
        self.assertIsNone(tracking(({"tracking": 0.1}, -12, 9, 12, 10, 90)))

    def test_trial_failure_does_not_leave_formatting(self):
        b = continuation("布局自动跨行核对完整保留后文")
        page = example()
        page["sections"][0]["columns"][0]["blocks"] = [b]
        ir = {"pages": [page]}
        record = {(0, 0): (b, norm(b["runs"][0]["text"]), [10], [11])}
        with (
            TemporaryDirectory() as temp,
            patch("pymupdf.open"),
            patch("flowdoc.quality.compile_doc", side_effect=ValueError("deliberate")),
        ):
            path = Path(temp) / "doc.docx"
            path.with_suffix(".pdf").touch()
            with (
                patch("flowdoc.wrap.observe", return_value=record),
                patch(
                    "flowdoc.scan_wrap.landmarks",
                    return_value=({(0, 0, 0, "b"): (23, 5)}, {}),
                ),
            ):
                with self.assertRaises(ValueError):
                    recover_wraps(None, ir, path, path, {}, [], {}, "word")
            self.assertNotIn("wrap_at", b)
            with (
                patch(
                    "flowdoc.scan_width.widths",
                    return_value={(0, 0, 0): (b, -22, 21, 12, 10, 90)},
                ),
                patch("flowdoc.scan_width.landmarks", return_value=({}, {})),
            ):
                with self.assertRaises(ValueError):
                    calibrate_widths(None, ir, path, path, {}, [], {}, "word")
            self.assertNotIn("tracking", b)

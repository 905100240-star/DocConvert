import cv2
import numpy as np
import pymupdf as fitz
from unittest import TestCase

from flowdoc.scan_ink import propose_ink, recover_ink


def synthetic(brush=True, move=0, colour=(255, 125, 155), kind=None):
    # Freehand zigzags and a colour ring in a made-up layout.
    im = np.full((900, 1200, 3), 255, np.uint8)
    box = (300, 240, 660, 600)
    cv2.circle(im, (480, 420), 172, colour, 14)
    cv2.circle(im, (480, 420), 135, colour, 8)
    stamp = im.max(2) != im.min(2)
    for i in range(3):
        cv2.putText(
            im,
            "Letter 123",
            (200 + 180 * i, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (10, 10, 10),
            2,
        )
    if brush:
        for line in (
            ((608, 401), (667, 335), (625, 484), (683, 451), (602, 418)),
            ((711, 408), (787, 451), (696, 477), (748, 390)),
            ((806, 455), (855, 398), (870, 484), (808, 423)),
        ):
            pts = np.array(line, np.int32) + (move, 0)
            cv2.polylines(
                im, [pts.astype(np.int32)], False, (32, 34, 36), 4, cv2.LINE_AA
            )
    elif kind == "table":
        for i in range(4):
            cv2.rectangle(im, (565 + 80 * i, 388), (645 + 80 * i, 509), (12, 14, 13), 3)
    elif kind == "boxes":
        for i in range(4):
            cv2.rectangle(im, (565 + 95 * i, 388), (640 + 95 * i, 509), (12, 14, 13), 3)
    elif kind == "noise":
        rng = np.random.default_rng(492)
        im[rng.integers(0, 900, 2000), rng.integers(0, 1200, 2000), :] = 0
    elif kind == "text":
        cv2.putText(im, "MWXXA", (450, 440), cv2.FONT_HERSHEY_SIMPLEX, 4, (2, 2, 2), 4)
    else:
        cv2.putText(
            im, "125.00", (550, 430), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (12, 14, 13), 3
        )
    spans = [
        dict(
            id=f"t{i}",
            source="ocr",
            size=48,
            confidence=0.98,
            text="Letter 123",
            box=[200 + 180 * i, 58, 356 + 180 * i, 108],
        )
        for i in range(3)
    ]
    return im, stamp, box, spans


class ScanInkTests(TestCase):
    def test_source_pixels_and_ocr_ownership(self):
        for colour in ((255, 100, 140), (105, 235, 125), (45, 140, 240)):
            with self.subTest(colour=colour):
                rgb, _, box, spans = synthetic(colour=colour)
                spans.append(
                    dict(
                        id="mark",
                        source="ocr",
                        size=48,
                        confidence=0.96,
                        text="x",
                        box=[689, 379, 803, 493],
                    )
                )
                with fitz.open() as pdf:
                    page = pdf.new_page(width=rgb.shape[1], height=rgb.shape[0])
                    page.insert_image(
                        page.rect,
                        stream=cv2.imencode(".png", rgb[:, :, ::-1])[1].tobytes(),
                    )
                    clip, png, ids = propose_ink(page, box, spans)
                    self.assertEqual(ids, ["mark"])
                    self.assertEqual(
                        propose_ink(page, box, list(reversed(spans))), (clip, png, ids)
                    )
                x, y, u, v = map(round, clip)
                self.assertLess(x, box[2])
                self.assertGreater(u, box[2])
                pixels = cv2.imdecode(
                    np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED
                )
                visible = pixels[:, :, 3] > 0
                self.assertFalse(np.any(pixels[~visible]))
                self.assertTrue(
                    np.array_equal(pixels[visible, :3], rgb[y:v, x:u][visible, ::-1])
                )
                self.assertLess(visible.mean(), 0.35)

    def test_zoom_and_mirror_invariance(self):
        rgb, stamp, box, spans = synthetic()
        for zoom, mirror in ((0.64, False), (1.1, True), (1.45, False)):
            with self.subTest(zoom=zoom, mirror=mirror):
                source = cv2.resize(rgb, None, fx=zoom, fy=zoom)
                mask = cv2.resize(stamp.astype(np.uint8), None, fx=zoom, fy=zoom) > 0
                width = source.shape[1]

                def coords(b):
                    x, y, u, v = [z * zoom for z in b]
                    return (width - u, y, width - x, v) if mirror else (x, y, u, v)

                if mirror:
                    source = source[:, ::-1].copy()
                    mask = mask[:, ::-1].copy()
                items = [
                    dict(s, box=coords(s["box"]), size=s["size"] * zoom) for s in spans
                ]
                result = recover_ink(source, mask, coords(box), items, 0, 0, 1)
                self.assertTrue(result.any())
                self.assertFalse((result & mask).any())
                self.assertFalse(result[: round(200 * zoom)].any())
                self.assertTrue((source[result].max(axis=1) < 235).all())

    def test_detached_and_regular_ink_rejected(self):
        for kind in ("table", "boxes", "noise", "text", "number", "detached"):
            with self.subTest(kind=kind):
                rgb, mask, box, spans = synthetic(
                    brush=kind == "detached", kind=kind, move=140
                )
                self.assertFalse(recover_ink(rgb, mask, box, spans, 0, 0, 1).any())
        rgb, mask, box, spans = synthetic()
        self.assertFalse(
            recover_ink(rgb, np.zeros_like(mask), box, spans, 0, 0, 1).any()
        )
        self.assertFalse(recover_ink(rgb, mask, box, [], 0, 0, 1).any())

    def test_numeric_native_formula_or_regular_ocr_never_claimed(self):
        rgb, mask, box, spans = synthetic()
        near = dict(
            id="unrelated",
            source="ocr",
            size=48,
            confidence=0.98,
            text="X",
            box=[689, 379, 803, 493],
        )
        for props in (
            dict(text="８"),
            dict(text="A1"),
            dict(text="body"),
            dict(source="pdf"),
            dict(expr="x"),
            dict(vertical=True),
            dict(box=[699, 399, 800, 430]),
        ):
            with self.subTest(props=props):
                items = spans + [dict(near, **props)]
                self.assertFalse(recover_ink(rgb, mask, box, items, 0, 0, 1).any())

    def test_unrecognized_italic_heading(self):
        # Descenders and ascenders of large italic type may not share
        # apparent top and bottom edges relative to the small body size.
        spans = [
            dict(
                id=i,
                text="text",
                size=24,
                source="ocr",
                confidence=0.98,
                box=[20 + i * 65, 10, 80 + i * 65, 34],
            )
            for i in range(4)
        ]
        for face in ("tiit", "cobo", "heit"):
            with fitz.open() as pdf:
                page = pdf.new_page(width=580, height=380)
                page.draw_circle((225, 184), 80, color=(1, 0.45, 0.5), width=8)
                page.draw_circle((225, 184), 63, color=(1, 0.45, 0.5), width=6)
                page.insert_text((275, 204), "jQxz", fontname=face, fontsize=74)
                pix = page.get_pixmap()
                rgb = np.frombuffer(pix.samples, np.uint8).reshape(
                    pix.height, pix.width, 3
                )
                mask = np.ptp(rgb, axis=2) > 70
                self.assertFalse(
                    recover_ink(rgb, mask, [135, 94, 315, 274], spans, 0, 0, 1).any()
                )

    def test_no_non_scan_or_monochrome_proposal(self):
        rgb, _, box, spans = synthetic(colour=(224, 224, 224))
        with fitz.open() as pdf:
            page = pdf.new_page(width=1200, height=900)
            self.assertIsNone(propose_ink(page, box, spans))
            page.insert_image(
                page.rect, stream=cv2.imencode(".png", rgb[:, :, ::-1])[1].tobytes()
            )
            self.assertIsNone(propose_ink(page, box, spans))

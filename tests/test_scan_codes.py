"""Independent pixel, structure and ownership checks for scanned QR figures."""

from unittest import TestCase

import cv2
import numpy as np
import pymupdf as fitz

from flowdoc.scan_codes import discover, picture, verified


def symbol(text="sample", unit=4, turns=0, padding=4):
    # Sources vary in version, orientation and print scale. There is no decoding.
    modules = cv2.QRCodeEncoder_create().encode(text)
    y, x = np.where(modules == 0)
    cropped = modules[y.min() : y.max() + 1, x.min() : x.max() + 1]
    matrix = np.pad(np.rot90(cropped, turns), padding, constant_values=255)
    return np.repeat(np.repeat(matrix, unit, 0), unit, 1)


def paper(pdf, bitmap, scale=1, shift=(0, 0)):
    h, w = bitmap.shape[:2]
    l, t = shift
    p = pdf.new_page(width=w * scale + 2 * l, height=h * scale + 2 * t)
    box = fitz.Rect(l, t, l + w * scale, t + h * scale)
    ok, data = cv2.imencode(".png", bitmap)
    assert ok
    p.insert_image(box, stream=data.tobytes())
    return p


class ScanCodes(TestCase):
    def test_large_source_only_and_exact_original_pixels(self):
        for unit, n, turns, scale in [
            (2, 1, 0, 1),
            (5, 84, 1, 0.5),
            (3, 200, 2, 1.25),
            (6, 105, 3, 0.75),
        ]:
            with self.subTest(unit=unit), fitz.open() as pdf:
                im = symbol("x" * n, unit, turns)
                page = paper(pdf, im, scale)
                boxes = discover(page, [], [])
                self.assertEqual(len(boxes), 1)
                box = boxes[0]
                self.assertGreater(box[0], 0)
                self.assertLess(box[2], page.rect.width)
                self.assertTrue(verified(page, box))
                self.assertFalse(verified(page, page.rect))
                encoded = picture(page, box).getvalue()
                crop = cv2.imdecode(
                    np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE
                )
                self.assertTrue(
                    np.array_equal(crop, im[unit * 2 : -unit * 2, unit * 2 : -unit * 2])
                )
                with self.assertRaises(ValueError):
                    picture(page, page.rect)
                moved = list(box)
                moved[0] += unit
                self.assertFalse(verified(page, moved))

    def test_embedded_twice_and_conflicting_text(self):
        code = symbol()
        h, w = code.shape
        source = np.full((h * 3, w * 4), 255, np.uint8)
        source[h : h * 2, 0:w] = code
        source[h : h * 2, w * 2 : w * 3] = np.rot90(code)
        with fitz.open() as pdf:
            page = paper(pdf, source, scale=0.5, shift=(12, 24))
            boxes = sorted(discover(page, [], []))
            self.assertEqual(len(boxes), 2)
            for box in boxes:
                self.assertTrue(verified(page, box))
            first, second = boxes
            self.assertEqual(first[0], 16)
            self.assertEqual(first[1], (h + 8) / 2 + 24)
            self.assertEqual(
                discover(page, [], [{"type": "table", "box": first}]), [second]
            )
            for span in [
                {"source": "pdf", "text": "X", "box": first},
                {"source": "ocr", "text": "continuation", "box": first},
                {"source": "ocr", "text": "=", "expr": "=", "box": first},
                {"source": "ocr", "text": "X", "box": [first[0] - 20, *first[1:]]},
            ]:
                self.assertEqual(discover(page, [span], []), [second])

    def test_no_ordinary_artwork_or_broken_timing(self):
        code = symbol(unit=4, padding=4)
        corrupted = code.copy()
        corrupted[(4 + 6) * 4 : (4 + 7) * 4, (4 + 8) * 4 : -((4 + 8) * 4)] = 255
        for im in (
            np.ones_like(code) * 255,
            np.tile(code[:28], (4, 1)),
            corrupted,
            symbol(padding=0),
        ):
            with fitz.open() as pdf:
                page = paper(pdf, im)
                self.assertEqual(discover(page, [], []), [])

    def test_native_occlusion_and_partial_clip_not_exposed(self):
        im = symbol()
        with fitz.open() as pdf:
            page = paper(pdf, im)
            box = discover(page, [], [])[0]
            page.draw_rect((20, 20, 42, 45), fill=(1, 1, 1))
            self.assertFalse(verified(page, box))
            with self.assertRaises(ValueError):
                picture(page, box)
        with fitz.open() as pdf:
            page = paper(pdf, im)
            ref = page.get_contents()[0]
            stream = pdf.xref_stream(ref)
            pdf.update_stream(ref, b"q 0 0 32 32 re W n " + stream + b" Q")
            page = pdf.reload_page(page)
            self.assertEqual(discover(page, [], []), [])

    def test_large_code_with_extra_content_cannot_claim_sheet(self):
        im = symbol()
        im[:2, 8:20] = 0
        with fitz.open() as pdf:
            page = paper(pdf, im)
            self.assertEqual(discover(page, [], []), [])

    def test_colour_preserved_and_ocr_edge_noise_isolated(self):
        mono = symbol("a" * 64)
        image = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
        image[mono == 0] = [74, 34, 17]
        h, w = image.shape[:2]
        with fitz.open() as pdf:
            page = paper(pdf, image)
            edge = {
                "source": "ocr",
                "box": [0, 5, w, h / 3],
                "text": "o",
                "confidence": 0.32,
            }
            boxes = discover(page, [edge], [])
            self.assertEqual(len(boxes), 1)
            pixels = cv2.imdecode(
                np.frombuffer(picture(page, boxes[0]).getvalue(), np.uint8),
                cv2.IMREAD_COLOR,
            )
            self.assertTrue(np.array_equal(pixels, image[8:-8, 8:-8]))
            self.assertEqual(discover(page, [{**edge, "confidence": 0.98}], []), [])
            self.assertEqual(discover(page, [{**edge, "parts": ["s"]}], []), [])
            small = {**edge, "box": [w / 3, h / 3, w / 2, h / 2], "confidence": 0.98}
            self.assertEqual(discover(page, [small], []), boxes)

"""Image and multimodal position contracts. No test requires weights or a server."""

import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from tools.paddle_vl_probe import LocalVL, patches, positions


class VLProbeTests(unittest.TestCase):
    def test_unsigned_repack_preserves_integer_values(self):
        from tools.prepare_vl_u8 import unsigned

        values = np.arange(-128, 128, dtype=np.int16)
        packed = unsigned(values.astype(np.int8).tobytes())
        recovered = np.frombuffer(packed, np.uint8).astype(np.int16) - 128
        np.testing.assert_array_equal(values, recovered)

    def test_patch_order_and_channels(self):
        image = Image.new("RGB", (336, 336), (0, 255, 0))
        image.putpixel((14, 14), (255, 0, 0))
        x, h, w = patches(image)
        self.assertEqual((h, w), (12, 12))
        self.assertEqual(x.shape, (576, 3, 14, 14))
        np.testing.assert_array_equal(x[25, :, 0, 0], [1, -1, -1])
        np.testing.assert_array_equal(x[1, :, 0, 0], [-1, 1, -1])
        self.assertEqual(x.dtype, np.float32)

    def test_avoid_unbounded_vision_prefill(self):
        _, h, w = patches(Image.new("RGB", (1600, 800)))
        self.assertLessEqual(h * w, 400)
        with self.assertRaises(ValueError):
            patches(Image.new("RGB", (2200, 10)))

    def test_rotary_grid_and_prefix(self):
        pos, next_pos = positions(2, 2, 3, 2)
        self.assertEqual(pos.shape, (3, 1, 10))
        self.assertEqual(pos[0, 0].tolist(), [0, 1, 2, 2, 2, 2, 2, 2, 5, 6])
        self.assertEqual(pos[1, 0].tolist(), [0, 1, 2, 2, 2, 3, 3, 3, 5, 6])
        self.assertEqual(pos[2, 0].tolist(), [0, 1, 2, 3, 4, 2, 3, 4, 5, 6])
        self.assertEqual(next_pos, 7)

    def test_truncation_is_explicit(self):
        vl = object.__new__(LocalVL)
        vl.vision = Mock()
        vl.vision.run.return_value = [np.zeros((144, 4), np.float32)]
        vl.tokenizer = Mock()
        vl.tokenizer.encode.return_value.ids = [1, 101305] + [100295] * 144 + [77]
        vl.tokenizer.decode.return_value = "abc"
        vl.emb = Mock()
        vl.emb.run.return_value = [np.zeros((1, 147, 4), np.float32)]
        vl.first = Mock()
        vl.cached = Mock()
        vl.first.run.return_value = [np.array([[[0.0, 1.0, 0.0]]])]
        vl.first.get_outputs.return_value = [Mock()]
        self.assertFalse(vl.read(Image.new("RGB", (336, 336)), limit=1)["complete"])
        vl.cached.run.assert_not_called()

    def test_missing_model_stays_offline(self):
        import importlib.util
        import tempfile
        from pathlib import Path

        if not importlib.util.find_spec("tokenizers"):
            self.skipTest("Tokenizers is only required for the optional probe")
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Missing or incorrect"):
                LocalVL(Path(temp))

"""Optional local UniRec recognizer. Model I/O matches Topdu/OpenOCR UniRec ONNX."""

import json
from functools import cached_property

import numpy as np
import onnxruntime as ort
from PIL import Image

from .inference import ROOT
from .parse import digest

MODEL_DIR = ROOT / "unirec"
FILES = {
    "unirec_encoder.onnx": "eb6b5d38f16c4f1abc39bab47e8d4ec83103b3246f642bde599edf6634289392",
    "unirec_decoder.onnx": "334326c877856d7595614424f1e15d6b1aab6ba24c26c769f09ab38901d5021c",
    "unirec_tokenizer_mapping.json": "769c66284765415c022ec213ea7b5e5266824aef5c5ea61d72b9ef087da525cc",
}


def check_files(folder=MODEL_DIR):
    for name, sha in FILES.items():
        f = folder / name
        if not f.is_file() or digest(f) != sha:
            raise ValueError(f"Missing or incorrect UniRec model file: {f}")


def pixels(rgb):
    h, w = rgb.shape[:2]
    ratio = min(1, 960 / w, 1408 / h)
    dims = tuple(max(64, int(s * ratio) // 64 * 64) for s in (w, h))
    im = Image.fromarray(rgb).resize(dims, Image.Resampling.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 127.5 - 1
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class UniRec:
    def __init__(self, folder=MODEL_DIR):
        self.folder = folder
        self.calls = 0
        self.steps = 0

    @cached_property
    def sessions(self):
        check_files(self.folder)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        opt.inter_op_num_threads = 1
        opt.log_severity_level = 3
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        spec = json.loads(
            (self.folder / "unirec_tokenizer_mapping.json").read_text("utf8")
        )
        self.tokens = {int(k): v for k, v in spec["id_to_token"].items()}
        return tuple(
            ort.InferenceSession(
                str(self.folder / ("unirec_" + name + ".onnx")),
                opt,
                providers=["CPUExecutionProvider"],
            )
            for name in ("encoder", "decoder")
        )

    def read(self, rgb, limit=96):
        encoder, decoder = self.sessions
        k, v = encoder.run(["cross_k", "cross_v"], {"pixel_values": pixels(rgb)})
        self.calls += 1
        inputs = dict(cross_k=k, cross_v=v)
        cache = [f"past_{kind}_{i}" for i in range(6) for kind in ("key", "value")]
        inputs.update(dict.fromkeys(cache, np.zeros((1, 6, 0, 128), np.float32)))
        token = 0
        text = []
        scores = []
        for step in range(limit):
            inputs["input_ids"] = np.array([[token]], np.int64)
            inputs["position_ids"] = np.array([[step + 2]], np.int64)
            logits, *states = decoder.run(None, inputs)
            self.steps += 1
            row = logits[0, -1]
            token = int(row.argmax())
            if token == 2:
                s = (
                    "".join(text)
                    .replace("Ġ", " ")
                    .replace("Ċ", "\n")
                    .replace("<|sn|>", " ")
                    .strip()
                )
                if not s or "<|" in s or "\ufffd" in s:
                    break
                return s, round(float(np.mean(scores)), 4)
            if token < 5 or token not in self.tokens:
                break
            text.append(self.tokens[token])
            if len(text) > 7 and len(set(text[-7:])) == 1:
                break
            scores.append(float(1 / np.exp(row - row[token]).sum()))
            inputs.update(zip(cache, states, strict=True))
        # A truncated generation is unsuitable even as a second vote.
        return "", 0.0

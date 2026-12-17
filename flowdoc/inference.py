"""CPU-only, lazy sessions for local scan specialists. No downloads at inference time."""

import json
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pymupdf as fitz
import yaml

from .parse import digest

ROOT = Path(__file__).resolve().parents[1] / "models"
HASHES = {
    "det6/inference.onnx": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    "mfr/encoder_model.onnx": "080a3f660f08bc9ebcacdd96e34be6b6400f8c7e62d7cd0dd8251badc37f610b",
    "mfr/decoder_model.onnx": "917deb98e91a0453c5f234f58a0f32f9fb037de8527c7eb4ed394daf9e692f2a",
    "mfr/tokenizer.json": "4ffbeb2143e6a38324bb6111b7a8109530d38a076a8439aa5777535f0a32758a",
    "wired/inference.onnx": "bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f",
    "wireless/inference.onnx": "47515940ec5c37156e09aa9acb20c4e7e22456cad6ce49473661f1762fb46a78",
    "rec6/inference.onnx": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    "rec6/inference.yml": "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
}


def verified(name):
    path = ROOT / name
    if digest(path) != HASHES[name]:
        raise ValueError(f"Incorrect model file: {name}")
    return path


def raster(page, rect, scale=4):
    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale), clip=fitz.Rect(rect), alpha=False
    )
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def byte_alphabet():
    # Reverse the tokenizer's ByteLevel vocabulary without requiring transformers.
    shown = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    reverse = {chr(k): k for k in shown}
    for i, k in enumerate(n for n in range(256) if n not in shown):
        reverse[chr(256 + i)] = k
    return reverse


class Specialists:
    def __init__(self):
        self.sessions = {}
        self.calls = {}

    def run(self, name, **inputs):
        if name not in self.sessions:
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 3
            opt.inter_op_num_threads = 1
            opt.log_severity_level = 3
            self.sessions[name] = ort.InferenceSession(
                str(verified(name)),
                sess_options=opt,
                providers=["CPUExecutionProvider"],
            )
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.sessions[name].run(None, inputs)[0]

    @cached_property
    def tokens(self):
        spec = json.loads(verified("mfr/tokenizer.json").read_text(encoding="utf8"))
        rev = byte_alphabet()
        return {i: bytes(rev[c] for c in t) for t, i in spec["model"]["vocab"].items()}

    def formula(self, rgb, limit=84):
        arr = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
        x = arr.transpose(2, 0, 1)[None].astype("float32") / 127.5 - 1
        hidden = self.run("mfr/encoder_model.onnx", pixel_values=x)
        ids = [1]
        probs = []
        for _ in range(limit):
            logits = self.run(
                "mfr/decoder_model.onnx",
                input_ids=np.asarray([ids], dtype=np.int64),
                encoder_hidden_states=hidden,
            )[0, -1, :]
            token = int(np.argmax(logits))
            if token == 2:
                v = b"".join(self.tokens[i] for i in ids[1:]).decode("utf8", "replace")
                return v, round(float(np.mean(probs)), 4) if probs else 0.0
            if token < 5 or (len(ids) > 8 and ids[-7:] == [token] * 7):
                break
            probs.append(1 / np.exp(logits - logits[token]).sum())
            ids.append(token)
        return "", 0.0

    @cached_property
    def alphabet(self):
        chars = yaml.safe_load(verified("rec6/inference.yml").read_text("utf8"))[
            "PostProcess"
        ]["character_dict"]
        return [""] + chars + [" "]

    def recognize(self, rgb):
        """Greedy CTC on one isolated horizontal line."""
        return self.recognize_positions(rgb)[:2]

    def recognize_positions(self, rgb):
        """Return CTC peaks in normalized crop coordinates, excluding right padding."""
        h, w = rgb.shape[:2]
        span = min(2400, max(8, round(w * 48 / h)))
        row = np.zeros((48, max(320, span), 3), np.float32)
        row[:, :span] = (
            cv2.resize(rgb[:, :, ::-1], (span, 48)).astype(np.float32) / 127.5 - 1.0
        )
        pred = self.run("rec6/inference.onnx", x=row.transpose(2, 0, 1)[None])[0]
        ids = pred.argmax(1)
        sel = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
        if not sel.any():
            return "", 0.0, []
        score = round(float(pred[sel, ids[sel]].mean()), 4)
        units = [self.alphabet[i] for i in ids[sel]]
        peaks = (
            (np.flatnonzero(sel) + 0.5) * row.shape[1] / (len(ids) * span)
        ).tolist()
        return "".join(units), score, [x for s, x in zip(units, peaks) for _ in s]

    def cells(self, rgb, kind):
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_CUBIC)
        return self.run(
            kind + "/inference.onnx",
            im_shape=np.float32([[640, 640]]),
            scale_factor=np.float32([[640 / h, 640 / w]]),
            image=x.transpose(2, 0, 1)[None].astype("float32") / 255.0,
        )

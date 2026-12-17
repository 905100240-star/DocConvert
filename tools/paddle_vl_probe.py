"""Offline CPU probe for NeroUCH/PaddleOCR-VL-1.8-ONNX (mixed INT8).

This command only returns recognition candidates, it never edits a document.
Input contracts: https://huggingface.co/NeroUCH/PaddleOCR-VL-1.8-ONNX
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image

from flowdoc.parse import digest

ROOT = Path(__file__).resolve().parents[1] / "models" / "paddle_vl18"
REVISION = "67415198d2480fab7a3de669e3be94c419017065"
FILES = {
    "decoder_cached.onnx": "21059d6863cbca38fb6add9f6f5f4ce8392808dc06c896259ad86bf2d70a4304",
    "decoder_cpu.weights": "8cd0018254c4e2b35742b73e00f1be673dd9281f95553c89aae37a824944bb1e",
    "decoder_prefill.onnx": "2ea40683846f8a0396f49806074635dacb9271ad63305110e08976be152671ba",
    "embedding.onnx": "4da3cc9510a8e7db777fdecec4792390227838633def57b5ef42c83f4a1705b0",
    "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
    "vision_encoder.onnx": "1aac51ca020e06cb76325a86b7cf40696f2385962905a8d6df8b841cb0a42c71",
    "vision_encoder.onnx.data": "b6b99409378b0d3cfee4cedbf1e591506bdcdd272226da5a9017086377b00531",
}
# Local unsigned representation of the same 127 quantized matrices. This
# avoids saturating U8S8 dot products on CPUs with AVX2 but without VNNI.
U8 = {
    "embedding.onnx": FILES["embedding.onnx"],
    "decoder_prefill.onnx": "fe6322c306ad0f952b23d97d73e47911488516a4eb8ff6e50da077f3e6ed2b13",
    "decoder_cached.onnx": "3b2514bceabdfa4a8a298e3741effd63f458dc25d8850851a2e0539047219022",
    "decoder_cpu.weights": "e364679c37473a61bd848c36cbd6f061b5b0a1dd64f5f7156029cd2236fd014d",
}
COMMANDS = {
    "ocr": "OCR:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
}
IMAGE = 100295


def patches(image):
    """Prepare RGB tiles for a small crop, with a CPU working-set limit."""
    w, h = image.size
    if not min(w, h) or max(w, h) > 100 * min(w, h):
        raise ValueError("Use a single nonempty crop, at most 100:1.")
    # Round on the merged grid. Limit very large crops to 400 visual tokens.
    ratio = max(1, 28 / min(w, h))
    width, height = round(w * ratio), round(h * ratio)
    gw, gh = round(width / 28), round(height / 28)
    if not 144 <= gw * gh <= 400:
        side = 12 if gw * gh < 144 else 20
        choose = math.ceil if side == 12 else math.floor
        gw = max(1, choose(side * math.sqrt(w / h)))
        gh = max(1, choose(side * math.sqrt(h / w)))
    im = image.convert("RGB").resize((28 * gw, 28 * gh), Image.Resampling.BICUBIC)
    arr = (np.asarray(im, dtype=np.float32) / 255 - 0.5) * 2
    blocks = arr.reshape(gh * 2, 14, gw * 2, 14, 3).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(blocks.reshape(-1, 3, 14, 14)), gh, gw


def positions(prefix, height, width, suffix):
    """Three rotary coordinates, shared by text and a single visual grid."""
    coords = np.indices((1, height, width), dtype=np.int64).reshape(3, -1) + prefix
    head = np.broadcast_to(np.arange(prefix, dtype=np.int64), (3, prefix))
    end = prefix + max(height, width)
    tail = np.broadcast_to(end + np.arange(suffix, dtype=np.int64), (3, suffix))
    return np.concatenate((head, coords, tail), axis=1)[:, None, :], end + suffix


class LocalVL:
    def __init__(self, folder=ROOT, threads=4):
        from tokenizers import Tokenizer

        start = perf_counter()
        for name, expected in (FILES | U8).items():
            f = (folder / "u8" if name in U8 else folder) / name
            if not f.is_file() or digest(f) != expected:
                raise ValueError(f"Missing or incorrect local model file: {name}")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.verified_s = round(perf_counter() - start, 3)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(stem):
            return ort.InferenceSession(
                str(
                    (folder / "u8" if (stem + ".onnx") in U8 else folder)
                    / (stem + ".onnx")
                ),
                opts,
                providers=["CPUExecutionProvider"],
            )

        self.vision = load("vision_encoder")
        self.emb = load("embedding")
        self.first = load("decoder_prefill")
        self.cached = load("decoder_cached")
        self.init_s = round(perf_counter() - start, 3)

    def read(self, image, task="ocr", limit=96):
        if not 1 <= limit <= 384:
            raise ValueError("Expected a token budget from 1 to 384")
        begin = perf_counter()
        x, h, w = patches(image)
        grid = np.array([[1, 2 * h, 2 * w]], np.int64)
        features = self.vision.run(
            ["image_embeds"], dict(pixel_values=x, image_grid_thw=grid)
        )[0]
        text = (
            "<|begin_of_sentence|>User: <|IMAGE_START|>"
            + "<|IMAGE_PLACEHOLDER|>" * (w * h)
            + "<|IMAGE_END|>"
            + COMMANDS[task]
            + "\nAssistant:\n"
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        start = ids.index(101305) + 1
        if len(features) != w * h or ids[start : start + w * h] != [IMAGE] * (w * h):
            raise ValueError("Image tokens and model grid differ")
        length = len(ids)
        pos, next_pos = positions(start, h, w, length - start - w * h)
        indices = np.asarray([ids], np.int64)
        mask = np.triu(
            np.full((1, 1, length, length), np.finfo(np.float32).min, np.float32), 1
        )
        session = self.first
        memory = {}
        output = []
        first_s = None
        vision_s = round(perf_counter() - begin, 3)
        stopped = False
        for i in range(limit):
            vec = self.emb.run(None, dict(input_ids=indices))[0]
            if i == 0:
                vec[0, start : start + w * h] = features
            feeds = dict(
                inputs_embeds=vec, position_ids=pos, attention_mask=mask, **memory
            )
            logits, *states = session.run(None, feeds)
            if not i:
                first_s = round(perf_counter() - begin, 3)
            token = int(logits[0, -1].argmax())
            if token == 2:
                stopped = True
                break
            output.append(token)
            if len(output) >= 10 and len(set(output[-10:])) == 1:
                break
            memory = {
                meta.name.replace("present_", "past_", 1): state
                for meta, state in zip(session.get_outputs()[1:], states, strict=True)
            }
            session = self.cached
            indices = np.array([[token]], np.int64)
            pos = np.full((3, 1, 1), next_pos + i, np.int64)
            mask = np.zeros((1, 1, 1, length + i + 1), np.float32)
        return dict(
            task=task,
            text=self.tokenizer.decode(output, skip_special_tokens=False),
            complete=stopped,
            generated=len(output),
            visual_tokens=w * h,
            vision_s=vision_s,
            first_token_s=first_s,
            seconds=round(perf_counter() - begin, 3),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", type=Path, nargs="+", help="Local PNG or JPEG crops")
    parser.add_argument("--task", choices=COMMANDS, default="ocr")
    parser.add_argument("--limit", type=int, default=96)
    args = parser.parse_args()
    model = LocalVL()
    for file in args.crop:
        with Image.open(file) as image:
            result = model.read(image, args.task, args.limit)
        print(
            json.dumps(
                dict(file=file.name, revision=REVISION, init_s=model.init_s, **result),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()

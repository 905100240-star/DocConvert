"""Optional PP-DocLayoutV4 CPU inference. Only the shipped, checksummed ONNX graph."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pymupdf as fitz

from .parse import digest, overlap, rounded

DEFAULT = Path(__file__).resolve().parents[1] / "models" / "layout" / "inference.onnx"
SHA256 = "47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75"
LABELS = (
    "abstract algorithm aside_text chart content display_formula doc_title "
    "figure_title footer footer_image footnote formula_number header header_image "
    "image inline_formula number paragraph_title reference reference_content seal "
    "table text vertical_text vision_footnote"
).split()


class Layout:
    def __init__(self, path=DEFAULT):
        if digest(path) != SHA256:
            raise ValueError("Layout model checksum mismatch")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def detect(self, page):
        w, h = page.rect.width, page.rect.height
        zoom = 1250 / max(w, h)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        x = cv2.resize(arr, (800, 800), interpolation=cv2.INTER_CUBIC)
        inputs = dict(
            im_shape=np.float32([[800, 800]]),
            scale_factor=np.float32([[800 / h, 800 / w]]),
            image=x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0,
        )
        boxes = self.session.run(["fetch_name_0"], inputs)[0]
        records = []
        for k, score, *coords in boxes:
            if score < 0.50 or not 0 <= k < len(LABELS):
                continue
            rect = (
                fitz.Rect(
                    min(coords[::2]),
                    min(coords[1::2]),
                    max(coords[::2]),
                    max(coords[1::2]),
                )
                & page.rect
            )
            if rect.is_empty:
                continue
            label = LABELS[int(k)]
            if any(
                overlap(rect, b["box"]) > 0.84 and b["type"] == label for b in records
            ):
                continue
            records.append(
                dict(type=label, score=round(float(score), 4), box=rounded(rect))
            )
        return records

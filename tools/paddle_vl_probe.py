"""Offline CPU probe for NeroUCH/PaddleOCR-VL-1.8-ONNX (mixed INT8).

This command only returns recognition candidates, it never edits a document.
Input contracts: https://huggingface.co/NeroUCH/PaddleOCR-VL-1.8-ONNX
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from flowdoc.paddle_vl import COMMANDS, REVISION, LocalVL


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

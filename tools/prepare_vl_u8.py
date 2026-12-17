"""One-time deterministic U8U8 repack for the pinned local VL ONNX export.

Requires onnx 1.23.2 at preparation time, not for inference. The downloaded
graphs stay untouched. No network access or model training is involved.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from flowdoc.parse import digest
from tools.paddle_vl_probe import FILES, ROOT, U8


def unsigned(block):
    # Recenter q at 128, so that float(q - zero_point) * scale is unchanged.
    return (np.frombuffer(block, np.uint8) ^ np.uint8(128)).tobytes()


def prepare(root: Path = ROOT):
    import onnx

    for name, expected in FILES.items():
        if digest(root / name) != expected:
            raise ValueError(f"Unexpected input: {name}")
    dest = root / "u8"
    if dest.exists():
        if all(
            (dest / name).is_file() and digest(dest / name) == sha
            for name, sha in U8.items()
        ):
            return dest
        raise ValueError("Existing u8 folder has different contents")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "u8"
        stage.mkdir()
        weights = stage / "decoder_cpu.weights"
        shutil.copyfile(root / weights.name, weights)
        shutil.copyfile(root / "embedding.onnx", stage / "embedding.onnx")
        converted = set()
        for name in ("decoder_prefill.onnx", "decoder_cached.onnx"):
            graph = onnx.load(root / name, load_external_data=False)
            params = {p.name: p for p in graph.graph.initializer}
            origin = onnx.numpy_helper.from_array(
                np.asarray(128, np.uint8), name="vl_weight_origin"
            )
            graph.graph.initializer.append(origin)
            count = 0
            with weights.open("r+b") as buf:
                for node in graph.graph.node:
                    if node.op_type != "DynamicQuantizeMatMul":
                        continue
                    w = params[node.input[1]]
                    if len(node.input) != 3 or w.data_type != onnx.TensorProto.INT8:
                        raise ValueError("Unexpected decoder quantization")
                    attrs = {x.key: x.value for x in w.external_data}
                    offset, size = int(attrs["offset"]), int(attrs["length"])
                    if (offset, size) not in converted:
                        buf.seek(offset)
                        block = unsigned(buf.read(size))
                        buf.seek(offset)
                        buf.write(block)
                        converted.add((offset, size))
                    w.data_type = onnx.TensorProto.UINT8
                    node.input.append(origin.name)
                    count += 1
            if count != 127 or len(converted) != 127:
                raise ValueError("Unexpected set of quantized projections")
            (stage / name).write_bytes(graph.SerializeToString())
        for name, expected in U8.items():
            if digest(stage / name) != expected:
                raise ValueError(f"Unexpected output: {name}")
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(prepare())

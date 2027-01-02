"""Browser version of an OKrawl model for okrawl.fun/ask: ONNX, weights and embedding stored in 4 bits (~27 MB).

    pip install "optimum-onnx==0.1.0" "onnx==1.24.0" "onnxruntime==1.32.0" "accelerate==1.16.0" "transformers<5"
    python training/export_onnx.py ~/okrawl-train/runs/okrawl-1/hf web/models/okrawl-1-q4

Steps: export the Hugging Face folder with its key/value cache (opset 18, one shared embedding), quantize every
weight MatMul to 4 bits (MatMulNBits, symmetric, blocks of 32), and store the tied embedding as packed 4-bit values
that the graph unpacks once at load. Measured on OKrawl-1: loss 5.062 -> 5.085 on text it never saw, same top word
as the original for 89.6% of positions. The output folder gets model.onnx, tokenizer.json and model.json (sizes
for the page's progress bar). It is served from the site but not committed: the weights live on Hugging Face.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

EMB = "model.embed_tokens.weight"


def export_fp32(hf_dir: Path, out: Path) -> Path:
    from optimum.exporters.onnx import main_export
    main_export(str(hf_dir), output=str(out), task="text-generation-with-past", opset=18, no_post_process=False)
    return out / "model.onnx"


def embedding_4bit(model, block: int = 32):
    """Replaces the fp32 embedding with packed 4-bit values + per-block scales, unpacked in the graph."""
    from onnx import TensorProto, helper, numpy_helper
    init = next(i for i in model.graph.initializer if i.name == EMB)
    E = numpy_helper.to_array(init).astype(np.float32)
    model.graph.initializer.remove(init)
    R, C = E.shape
    Eb = E.reshape(R, C // block, block)
    scale = (np.abs(Eb).max(axis=2) / 7.0).astype(np.float32)
    scale[scale == 0] = 1e-8
    q = (np.clip(np.round(Eb / scale[..., None]), -8, 7).astype(np.int16) + 8).astype(np.uint8).reshape(R, C)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    model.graph.initializer.extend([
        numpy_helper.from_array(packed, EMB + "_p"),
        numpy_helper.from_array(scale.reshape(R, C // block, 1), EMB + "_s"),
        numpy_helper.from_array(np.array(15, np.uint8), EMB + "_m"),
        numpy_helper.from_array(np.array(4, np.uint8), EMB + "_4"),
        numpy_helper.from_array(np.array(8.0, np.float32), EMB + "_z"),
        numpy_helper.from_array(np.array([R, C // block, block], np.int64), EMB + "_shape3"),
        numpy_helper.from_array(np.array([R, C], np.int64), EMB + "_shape2"),
        numpy_helper.from_array(np.array([R, C // 2, 1], np.int64), EMB + "_shp"),
    ])
    nodes = [
        helper.make_node("BitwiseAnd", [EMB + "_p", EMB + "_m"], ["e_lo"]),
        helper.make_node("BitShift", [EMB + "_p", EMB + "_4"], ["e_hi"], direction="RIGHT"),
        helper.make_node("Reshape", ["e_lo", EMB + "_shp"], ["e_lo3"]),
        helper.make_node("Reshape", ["e_hi", EMB + "_shp"], ["e_hi3"]),
        helper.make_node("Concat", ["e_lo3", "e_hi3"], ["e_inter"], axis=2),
        helper.make_node("Reshape", ["e_inter", EMB + "_shape3"], ["e_q3"]),
        helper.make_node("Cast", ["e_q3"], ["e_f3"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["e_f3", EMB + "_z"], ["e_c3"]),
        helper.make_node("Mul", ["e_c3", EMB + "_s"], ["e_d3"]),
        helper.make_node("Reshape", ["e_d3", EMB + "_shape2"], [EMB]),
    ]
    for n in reversed(nodes):
        model.graph.node.insert(0, n)
    return model


def main(hf_dir: Path, out_dir: Path) -> None:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = export_fp32(hf_dir, Path(tmp))
        m = onnx.load(str(fp32))
        q = MatMulNBitsQuantizer(m, block_size=32, is_symmetric=True, accuracy_level=4)
        q.process()
        m = embedding_4bit(q.model.model)
        onnx.save(m, str(out_dir / "model.onnx"))
    shutil.copy(hf_dir / "tokenizer.json", out_dir / "tokenizer.json")
    card = json.loads((hf_dir / "okrawl.json").read_text()) if (hf_dir / "okrawl.json").exists() else {}
    info = {"model": card.get("name") or hf_dir.parent.name, "variant": "4-bit weights (block 32) and 4-bit embedding",
            "onnx_bytes": (out_dir / "model.onnx").stat().st_size,
            "tokenizer_bytes": (out_dir / "tokenizer.json").stat().st_size}
    (out_dir / "model.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]))

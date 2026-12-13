"""Export BiSeNet 79999_iter.pth to lightweight ONNX and verify numerical parity."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from backend.engine.bisenet import BiSeNetModel, NUM_CLASSES


def export_bisenet(pth_path: Path, onnx_path: Path) -> None:
    model = BiSeNetModel(n_classes=NUM_CLASSES)
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32)
    with torch.inference_mode():
        pt_out = model(dummy).numpy()

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
    ort_ms = (time.perf_counter() - t0) * 1000.0

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    arg_match = float(np.mean(np.argmax(pt_out, axis=1) == np.argmax(ort_out, axis=1)))
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported {onnx_path} ({size_mb:.2f} MB)")
    print(f"ONNX latency: {ort_ms:.1f} ms | max logit diff: {max_diff:.6f} | pixel argmax match: {arg_match*100:.4f}%")
    if max_diff > 1e-3 or arg_match < 0.999:
        raise RuntimeError(f"Parity check failed: max_diff={max_diff}, arg_match={arg_match}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    export_bisenet(root / "model_pth" / "79999_iter.pth", root / "model_pth" / "bisenet.onnx")

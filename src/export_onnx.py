"""Export the trained 1D-CNN to ONNX FP32 and quantize to INT8.

Pipeline:  PyTorch checkpoint -> ONNX (opset 17, dynamic batch)
           -> INT8 post-training quantization (static, QDQ, per-channel
              weights, 256-window calibration set drawn from TRAIN sites
              only -- calibration data never touches val/test sites).
"""
import json
import os
import numpy as np
import torch

from configs import (PT_PATH, ONNX_FP32_PATH, ONNX_INT8_PATH,
                     MODEL_CONFIG_PATH, TRAIN_SITES, CLASSES)
from src.model import EdgeWILDNet, count_parameters
from src.splits import load_pool, split_indices

CALIB_WINDOWS = 256
OPSET = 17


def export_fp32(model: torch.nn.Module, dummy: torch.Tensor) -> None:
    model.eval()
    torch.onnx.export(
        model, dummy, ONNX_FP32_PATH, opset_version=OPSET,
        input_names=["csi_window"], output_names=["logits"],
        dynamic_axes={"csi_window": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
    )
    # The torch 2.x dynamo exporter may write weights to an external
    # <model>.onnx.data file. Re-save inline so a single .onnx is portable.
    import onnx
    m = onnx.load(ONNX_FP32_PATH, load_external_data=True)
    onnx.save_model(m, ONNX_FP32_PATH, save_as_external_data=False)
    data_sidecar = ONNX_FP32_PATH + ".data"
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)
    print(f"FP32 ONNX  -> {ONNX_FP32_PATH} (inline weights)")


def calib_reader():
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader

    X, y, sites = load_pool()
    tr, _, _ = split_indices(sites, protocol="site")
    rng = np.random.default_rng(0)
    pick = rng.choice(tr, CALIB_WINDOWS, replace=False)

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self.gen = iter(pick)

        def get_next(self):
            try:
                j = int(next(self.gen))
            except StopIteration:
                return None
            x = np.asarray(X[j], dtype=np.float32)[None]   # (1, 60, 512)
            return {"csi_window": x}

    return _Reader()


def export_int8() -> None:
    from onnxruntime.quantization import (quantize_static, QuantFormat,
                                          QuantType, CalibrationMethod)
    quantize_static(
        model_input=ONNX_FP32_PATH,
        model_output=ONNX_INT8_PATH,
        calibration_data_reader=calib_reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,          # per-channel by default
        calibrate_method=CalibrationMethod.MinMax,
    )
    print(f"INT8 ONNX  -> {ONNX_INT8_PATH}")


def main() -> None:
    ckpt = torch.load(PT_PATH, map_location="cpu", weights_only=True)
    model = EdgeWILDNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded checkpoint, params={count_parameters(model):,}")

    dummy = torch.randn(1, 60, 512)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 4)

    export_fp32(model, dummy)
    export_int8()

    cfg = {
        "task": "EdgeWILD wildlife presence classification",
        "classes": CLASSES,
        "input": {"name": "csi_window", "shape": [1, 60, 512],
                  "layout": "channels x time",
                  "channels": "0-29 CSI amplitude (z-scored), "
                              "30-59 phase-difference (z-scored)"},
        "fs_hz": 250.0, "window_s": 2.048,
        "preprocessing": "amplitude + first-order phase-difference, per-window z-score (Hampel despiking ablated OFF; see results/metrics_hampel_ablation.json)",
        "framework": "pytorch -> onnx opset 17 -> int8 static PTQ (QDQ)",
        "calibration": f"{CALIB_WINDOWS} windows, train sites only",
        "opset": OPSET,
    }
    with open(MODEL_CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"config     -> {MODEL_CONFIG_PATH}")


if __name__ == "__main__":
    main()

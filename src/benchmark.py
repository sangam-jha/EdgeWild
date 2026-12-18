"""Edge benchmark: latency and model size versus the EdgeWILD targets.

Targets (from the project brief):
  * CPU inference latency < 50 ms per 2.048 s CSI window
  * model size < 5 MB

Measured configurations:
  * PyTorch (CPU, 1 thread)  -- the training-time baseline
  * ONNX Runtime FP32 (1 thread)
  * ONNX Runtime INT8 (1 thread)  -- the deployment configuration
  * ONNX Runtime INT8 (default threads) -- what a multicore box gets
"""
import json
import os
import time

import numpy as np
import onnxruntime as ort
import torch

from configs import (ONNX_FP32_PATH, ONNX_INT8_PATH, PT_PATH, BENCH_PATH,
                     CLASSES)
from src.model import EdgeWILDNet

WARMUP, RUNS = 50, 300


def bench_onnx(path: str, threads: int) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.RandomState(0).randn(1, 60, 512).astype(np.float32)
    for _ in range(WARMUP):
        sess.run(["logits"], {"csi_window": x})
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        sess.run(["logits"], {"csi_window": x})
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return {"mean_ms": round(float(ts.mean()), 3),
            "p50_ms": round(float(np.percentile(ts, 50)), 3),
            "p95_ms": round(float(np.percentile(ts, 95)), 3),
            "p99_ms": round(float(np.percentile(ts, 99)), 3)}


def bench_torch() -> dict:
    torch.set_num_threads(1)
    ckpt = torch.load(PT_PATH, map_location="cpu", weights_only=True)
    model = EdgeWILDNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x = torch.randn(1, 60, 512)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)
        ts = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return {"mean_ms": round(float(ts.mean()), 3),
            "p50_ms": round(float(np.percentile(ts, 50)), 3),
            "p95_ms": round(float(np.percentile(ts, 95)), 3),
            "p99_ms": round(float(np.percentile(ts, 99)), 3)}


def mb(path: str) -> float:
    return round(os.path.getsize(path) / 1024 / 1024, 4)


def main() -> None:
    n_cores = os.cpu_count() or 1
    result = {
        "targets": {"latency_ms": 50.0, "size_mb": 5.0},
        "hardware": {"cpu_cores": n_cores,
                      "note": "sandbox 2-core x86_64, single-thread pinning "
                              "represents a low-power edge box"},
        "latency_ms": {
            "pytorch_fp32_1t": bench_torch(),
            "onnx_fp32_1t": bench_onnx(ONNX_FP32_PATH, 1),
            "onnx_int8_1t": bench_onnx(ONNX_INT8_PATH, 1),
            "onnx_int8_default": bench_onnx(ONNX_INT8_PATH, 0),
        },
        "sizes_mb": {
            "pytorch_pt": mb(PT_PATH),
            "onnx_fp32": mb(ONNX_FP32_PATH),
            "onnx_int8": mb(ONNX_INT8_PATH),
        },
        "classes": CLASSES,
    }
    ok_lat = result["latency_ms"]["onnx_int8_1t"]["p95_ms"] < 50.0
    ok_size = result["sizes_mb"]["onnx_int8"] < 5.0
    result["targets_met"] = {"latency_p95_below_50ms": bool(ok_lat),
                             "size_below_5mb": bool(ok_size)}

    with open(BENCH_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(f"{'config':22s} {'mean':>8s} {'p50':>8s} {'p95':>8s} {'p99':>8s}")
    for k, v in result["latency_ms"].items():
        print(f"{k:22s} {v['mean_ms']:7.2f} {v['p50_ms']:7.2f} "
              f"{v['p95_ms']:7.2f} {v['p99_ms']:7.2f}   (ms)")
    print()
    for k, v in result["sizes_mb"].items():
        print(f"size {k:16s} {v:8.3f} MB")
    print(f"\nINT8 p95 {result['latency_ms']['onnx_int8_1t']['p95_ms']} ms "
          f"< 50 ms: {ok_lat};  size {result['sizes_mb']['onnx_int8']} MB "
          f"< 5 MB: {ok_size}")
    print(f"benchmark -> {BENCH_PATH}")


if __name__ == "__main__":
    main()

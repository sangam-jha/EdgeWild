"""Evaluate FP32 and INT8 ONNX models on the site-disjoint test set.

Writes results/metrics.json merging:
  * the PyTorch training history + test metrics (from train.py)
  * ONNX FP32 and INT8 test metrics (this script)
so the report has every number in one place.
"""
import json
import numpy as np
import onnxruntime as ort
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

from configs import (ONNX_FP32_PATH, ONNX_INT8_PATH, METRICS_PATH,
                     HISTORY_PATH, RESULTS_DIR, CLASSES)
from src.splits import load_pool, split_indices


def predict(path: str, X, idx) -> np.ndarray:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    out = []
    for j in idx:
        x = np.asarray(X[int(j)], dtype=np.float32)[None]
        out.append(sess.run(["logits"], {"csi_window": x})[0])
    logits = np.concatenate(out)
    return logits.argmax(axis=1)


def metrics_for(path: str, X, y, te) -> dict:
    pred = predict(path, X, te)
    return {
        "accuracy": round(float(accuracy_score(y[te], pred)), 4),
        "macro_f1": round(float(f1_score(y[te], pred, average="macro")), 4),
        "confusion": confusion_matrix(y[te], pred).tolist(),
        "per_class": classification_report(
            y[te], pred, target_names=CLASSES, output_dict=True,
            zero_division=0),
    }


def main() -> None:
    X, y, sites = load_pool()
    tr, va, te = split_indices(sites, protocol="site")

    with open(HISTORY_PATH) as f:
        history = json.load(f)

    metrics = {
        "torch_pt": {
            "test_accuracy": history["test_accuracy"],
            "test_macro_f1": history["test_macro_f1"],
            "test_confusion": history["test_confusion"],
            "parameters": history["parameters"],
        },
        "onnx_fp32": metrics_for(ONNX_FP32_PATH, X, y, te),
        "onnx_int8": metrics_for(ONNX_INT8_PATH, X, y, te),
        "training": {
            "protocol": "site-disjoint (train sites 1-12, val 13-14, test 15-16)",
            "epochs": history["epochs"],
            "train_time_s": history["train_time_s"],
            "curve": {"train_loss": history["train_loss"],
                      "val_acc": history["val_acc"],
                      "val_macro_f1": history["val_macro_f1"]},
        },
    }
    try:
        with open(f"{RESULTS_DIR}/metrics_random_split.json") as f:
            rnd = json.load(f)
        metrics["random_split_leaky"] = {
            "test_accuracy": rnd["test_accuracy"],
            "test_macro_f1": rnd["test_macro_f1"],
        }
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"{'model':10s} {'accuracy':>9s} {'macro-F1':>9s}")
    print(f"{'torch pt':10s} {metrics['torch_pt']['test_accuracy']:9.4f} "
          f"{metrics['torch_pt']['test_macro_f1']:9.4f}")
    for k in ("onnx_fp32", "onnx_int8"):
        print(f"{k:10s} {metrics[k]['accuracy']:9.4f} "
              f"{metrics[k]['macro_f1']:9.4f}")
    if "random_split_leaky" in metrics:
        r = metrics["random_split_leaky"]
        print(f"{'random*':10s} {r['test_accuracy']:9.4f} "
              f"{r['test_macro_f1']:9.4f}   (*leaky split, for transparency)")
    print(f"\nmetrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()

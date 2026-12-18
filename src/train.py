"""Train the EdgeWILD 1D-CNN.

Usage:
    python -m src.train --protocol site       # the honest, headline model
    python -m src.train --protocol random     # leaky comparison model

Protocol 'site'   : train sites 1-12 / val sites 13-14 / test sites 15-16.
Protocol 'random' : window-random 75/12.5/12.5 split over the whole pool
                    (kept only to quantify leakage inflation).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from torch.utils.data import DataLoader

from configs import (SEED, CLASSES, PT_PATH, HISTORY_PATH, RESULTS_DIR)
from src.model import EdgeWILDNet, count_parameters
from src.splits import load_pool, split_indices, CSIDataset

EPOCHS = 14
BATCH = 64
LR = 3e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05


@torch.no_grad()
def evaluate(model, loader) -> tuple:
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        pred = model(xb).argmax(dim=1)
        ys.append(yb.numpy()); ps.append(pred.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return (accuracy_score(y, p), f1_score(y, p, average="macro"),
            confusion_matrix(y, p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["site", "random"], default="site")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    X, y, sites = load_pool()
    tr, va, te = split_indices(sites, protocol=args.protocol)
    print(f"protocol={args.protocol}  train={len(tr)}  val={len(va)}  test={len(te)}")

    dl_tr = DataLoader(CSIDataset(X, y, tr, augment=True), batch_size=BATCH,
                        shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(CSIDataset(X, y, va), batch_size=128, num_workers=0)
    dl_te = DataLoader(CSIDataset(X, y, te), batch_size=128, num_workers=0)

    model = EdgeWILDNet()
    print(f"parameters: {count_parameters(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    history = {"protocol": args.protocol, "train_loss": [], "val_acc": [],
               "val_macro_f1": [], "lr": []}
    best_f1, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for xb, yb in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb); seen += len(yb)
        sched.step()
        va_acc, va_f1, _ = evaluate(model, dl_va)
        history["train_loss"].append(round(tot / seen, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_macro_f1"].append(round(va_f1, 4))
        history["lr"].append(round(sched.get_last_lr()[0], 5))
        star = ""
        if va_f1 > best_f1:
            best_f1, best_state = va_f1, {k: v.clone() for k, v in
                                          model.state_dict().items()}
            star = "  <- best"
        print(f"epoch {epoch:2d}/{args.epochs}  loss {tot/seen:.4f}  "
              f"val acc {va_acc:.4f}  macro-F1 {va_f1:.4f}{star}", flush=True)

    train_time = time.time() - t0
    model.load_state_dict(best_state)

    if args.protocol == "site":
        torch.save({"state_dict": best_state, "classes": CLASSES}, PT_PATH)
        print(f"saved best checkpoint -> {PT_PATH}")

    te_acc, te_f1, te_cm = evaluate(model, dl_te)
    print(f"\nTEST ({args.protocol}): acc={te_acc:.4f}  macro-F1={te_f1:.4f}")
    print("confusion matrix (rows=true, cols=pred):")
    print("              " + "  ".join(f"{c[:9]:>9s}" for c in CLASSES))
    for i, row in enumerate(te_cm):
        print(f"{CLASSES[i]:>14s} " + "  ".join(f"{v:9d}" for v in row))

    # per-class report on the test set
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for xb, yb in dl_te:
            y_pred_all.append(model(xb).argmax(dim=1).numpy())
            y_true_all.append(yb.numpy())
    y_true, y_pred = np.concatenate(y_true_all), np.concatenate(y_pred_all)

    record = {
        "protocol": args.protocol,
        "epochs": args.epochs, "batch": BATCH, "lr": LR,
        "parameters": count_parameters(model),
        "train_time_s": round(train_time, 1),
        "test_accuracy": round(float(te_acc), 4),
        "test_macro_f1": round(float(te_f1), 4),
        "test_confusion": te_cm.tolist(),
        "per_class": classification_report(
            y_true, y_pred, target_names=CLASSES, output_dict=True,
            zero_division=0),
    }

    if args.protocol == "site":
        history.update(record)
        with open(HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)
    else:
        with open(f"{RESULTS_DIR}/metrics_random_split.json", "w") as f:
            json.dump(record, f, indent=2)
    print(f"done in {train_time:.0f}s")


if __name__ == "__main__":
    main()

"""Splits, datasets and leakage-safe evaluation protocol.

Two protocols share the same 10,240-window pool:

  * site      -- the honest protocol. Windows are grouped by *site*: the
                 model is trained on sites 1-12, model-selected on sites
                 13-14 and tested on sites 15-16. No window, session or
                 subject from a test site is ever seen in training.
  * random    -- the leaky protocol, kept only to *quantify* the inflation
                 caused by window-level random splits (windows from the
                 same session/site land in both train and test). Its
                 numbers are reported for transparency, never claimed.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from configs import (TRAIN_SITES, VAL_SITES, TEST_SITES, SEED,
                     X_ALL_PATH, Y_ALL_PATH, SITE_ALL_PATH)


def load_pool():
    X = np.load(X_ALL_PATH, mmap_mode="r")     # (N, 60, 512) float16
    y = np.load(Y_ALL_PATH)
    sites = np.load(SITE_ALL_PATH)
    return X, y, sites


def split_indices(sites: np.ndarray, protocol: str = "site",
                  train_frac: float = 0.75, seed: int = SEED):
    """Return (train_idx, val_idx, test_idx) for a protocol."""
    rng = np.random.default_rng(seed)
    if protocol == "site":
        tr = np.where(np.isin(sites, TRAIN_SITES))[0]
        va = np.where(np.isin(sites, VAL_SITES))[0]
        te = np.where(np.isin(sites, TEST_SITES))[0]
        return tr, va, te
    if protocol == "random":
        idx = rng.permutation(len(sites))
        n_tr = int(len(idx) * train_frac)
        n_va = (len(idx) - n_tr) // 2
        return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    raise ValueError(f"unknown protocol {protocol}")


class CSIDataset(Dataset):
    """Memory-mapped window dataset with light on-the-fly augmentation."""

    def __init__(self, X, y, idx, augment: bool = False, seed: int = SEED):
        self.X, self.y, self.idx = X, y, idx
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        # Deployed preprocessing (identical at inference time, see
        # src/preprocessing.py csi_window_to_input). Hampel despiking was
        # ablated OFF under the site-disjoint protocol - see
        # results/metrics_hampel_ablation.json.
        x = np.asarray(self.X[j], dtype=np.float32)      # (60, 512)
        label = int(self.y[j])
        if self.augment:
            rng = np.random.default_rng(self.seed * 1_000_003 + i)
            # 1) circular time shift
            shift = int(rng.integers(-32, 33))
            x = np.roll(x, shift, axis=1)
            # 2) per-window gain jitter
            x = x * rng.uniform(0.9, 1.1)
            # 3) additive gaussian noise
            x = x + rng.normal(0, 0.03, x.shape).astype(np.float32)
            # 4) channel dropout: mute one random amplitude/phase pair
            if rng.random() < 0.3:
                k = int(rng.integers(0, 30))
                x[k, :] = 0.0
                x[30 + k, :] = 0.0
        return torch.from_numpy(np.ascontiguousarray(x)), label

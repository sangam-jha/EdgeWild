"""Signal preprocessing shared by training and the live edge inference.

Pipeline (identical order everywhere):

    raw complex CSI  ->  |H| amplitude  +  first-order phase difference
                     ->  Hampel despiking (impulsive packet glitches)
                     ->  per-channel per-window z-score normalization

Because normalization statistics are computed *within each window*,
inference never depends on any training-set statistic: the edge device
runs exactly what training ran, window by window. That is the anti-leakage
guarantee of the preprocessing stage.
"""
import numpy as np


def hampel(x: np.ndarray, half_width: int = 2, n_sigmas: float = 4.0,
           axis: int = -1) -> np.ndarray:
    """Vectorized Hampel filter along `axis` (ABLATED - not deployed).

    A sample is replaced by the local median when it deviates more than
    `n_sigmas` x 1.4826*MAD from it. Under the site-disjoint protocol this
    filter reduced macro-F1 from 0.942 to 0.919: with small local windows
    the MAD estimate is unstable, so ~4 percent of samples get replaced
    even on clean data, which erases the weak quadruped gait envelope.
    It is kept available for radios with heavier impulse noise than the
    one simulated here; see results/metrics_hampel_ablation.json.
    """
    x = np.moveaxis(x, axis, -1)
    n = x.shape[-1]
    pad = [(0, 0)] * (x.ndim - 1) + [(half_width, half_width)]
    pad = [tuple(p) for p in pad]
    padded = np.pad(x, pad, mode="edge")
    win = np.stack([padded[..., i:i + n]
                    for i in range(2 * half_width + 1)], axis=0)
    med = np.median(win, axis=0)
    mad = np.median(np.abs(win - med), axis=0)
    thr = n_sigmas * 1.4826 * mad
    out = np.where(np.abs(x - med) > thr, med, x)
    return np.moveaxis(out, -1, axis)


def zscore_per_channel(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return (x - mu) / (sd + eps)


def csi_window_to_input(H: np.ndarray, despike: bool = False) -> np.ndarray:
    """Complex CSI window (N_SUB, WIN) -> model input (60, WIN) float32.

    This is the *deployed* preprocessing contract of the ONNX model:
    z-scored amplitude + z-scored first-order phase difference. The
    optional Hampel despiking (`despike=True`) was ablated and is off by
    default (see hampel docstring).
    """
    amp = np.abs(H)
    phase = np.angle(H)
    dphase = np.diff(phase, axis=1, prepend=phase[:, :1])
    feats = np.concatenate([zscore_per_channel(amp),
                            zscore_per_channel(dphase)], axis=0)
    if despike:
        feats = hampel(feats, half_width=2, n_sigmas=4.0)
    return feats.astype(np.float32)

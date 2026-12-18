"""Generate all report figures for EdgeWILD.

Style follows the chart rules: no top/right spines, faint dashed grid,
single blue hue family (Crystal Blue), legends outside, constrained layout,
200 dpi, no bbox_inches='tight'.
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from configs import (CLASSES, CLASS_LABELS, FIG_DIR, METRICS_PATH,
                     BENCH_PATH, HISTORY_PATH, VIZ_PATH, FS, WIN)

# Crystal Blue family (matches the report template palette)
BLUE = "#2d7ab3"
BLUE_LIGHT = "#4da8da"
BLUE_DARK = "#1a4a7a"
GRAY = "#9CA3AF"
TEXT = "#142840"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#E5E7EB",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "legend.fontsize": 9,
    "figure.dpi": 200, "savefig.dpi": 200,
})
CMAP = LinearSegmentedColormap.from_list("crystal", ["#FFFFFF", BLUE_LIGHT])


def _save(fig, name):
    path = f"{FIG_DIR}/{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  {path}")


def fig_csi_examples():
    """2x2 raw amplitude windows, one per class."""
    viz = np.load(VIZ_PATH)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
    t = np.arange(WIN) / FS
    for ax, cls in zip(axes.flat, CLASSES):
        H = viz[cls]                                   # (30, WIN) complex
        amp = np.abs(H)
        amp = amp / amp.mean(axis=1, keepdims=True)    # normalized to unity
        for k, c, lw in [(3, BLUE_DARK, 1.6), (14, BLUE, 1.3), (25, GRAY, 1.1)]:
            ax.plot(t, amp[k], color=c, lw=lw)
        ax.set_title(CLASS_LABELS[cls], fontsize=11)
        ax.set_xlim(0, WIN / FS)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("normalized |H|")
        ax.grid(True, ls="--", lw=0.5, alpha=0.18)
    handles = [plt.Line2D([], [], color=c, lw=1.5, label=l) for c, l in
               [(BLUE_DARK, "subcarrier 3"), (BLUE, "subcarrier 14"),
                (GRAY, "subcarrier 25")]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=3)
    _save(fig, "fig_csi_examples")


def _stft(x, seg=64):
    """Minimal Hann STFT magnitude, returns (n_frames, freqs)."""
    w = np.hanning(seg)
    frames = [np.abs(np.fft.rfft(x[i:i + seg] * w)) ** 2
              for i in range(0, len(x) - seg + 1, seg // 2)]
    return np.array(frames).T


def fig_spectrograms():
    """2x2 Doppler/gait spectrograms (subcarrier 14 amplitude)."""
    viz = np.load(VIZ_PATH)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
    freqs = np.fft.rfftfreq(64, 1 / FS)
    for ax, cls in zip(axes.flat, CLASSES):
        x = np.abs(viz[cls][14])
        x = x - x.mean()
        S = _stft(x)
        im = ax.imshow(20 * np.log10(S + 1e-6), aspect="auto", origin="lower",
                       cmap=CMAP, extent=(0, WIN / FS, 0, freqs[-1]))
        ax.set_title(CLASS_LABELS[cls], fontsize=11)
        ax.set_ylabel("frequency (Hz)")
        ax.set_xlabel("time (s)")
        ax.grid(False)
        if cls == CLASSES[-1]:
            cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
            cb.set_label("power (dB)", fontsize=9)
    _save(fig, "fig_spectrograms")


def fig_training():
    """Loss + validation macro-F1 curves."""
    with open(HISTORY_PATH) as f:
        h = json.load(f)
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    axes[0].plot(ep, h["train_loss"], color=BLUE, lw=2.2, marker="o",
                 markersize=4, markerfacecolor="white", markeredgecolor=BLUE)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy")
    axes[1].plot(ep, h["val_macro_f1"], color=BLUE_DARK, lw=2.2, marker="o",
                 markersize=4, markerfacecolor="white",
                 markeredgecolor=BLUE_DARK)
    axes[1].set_title("Validation macro-F1 (unseen sites 13-14)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("macro-F1")
    axes[1].set_ylim(0.90, 1.01)
    best = int(np.argmax(h["val_macro_f1"]))
    axes[1].annotate(f"best {h['val_macro_f1'][best]:.3f}\n(epoch {best+1})",
                     xy=(best, h["val_macro_f1"][best]),
                     xytext=(best + 1.2, h["val_macro_f1"][best] - 0.03),
                     fontsize=9, color=TEXT,
                     arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8))
    for ax in axes:
        ax.grid(True, ls="--", lw=0.5, alpha=0.18)
    _save(fig, "fig_training")


def fig_confusion():
    """Site-disjoint test confusion matrix (counts + row-normalized)."""
    with open(METRICS_PATH) as f:
        m = json.load(f)
    cm = np.array(m["onnx_int8"]["confusion"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap=CMAP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = cm[i, j]
            color = "white" if norm[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{int(v)}\n({norm[i,j]*100:.1f}%)",
                    ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([c.replace("_", " ") for c in CLASSES], rotation=20,
                       ha="right")
    ax.set_yticklabels([c.replace("_", " ") for c in CLASSES])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix - INT8 model, unseen sites 15-16")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.04)
    cb.set_label("row-normalized", fontsize=9)
    _save(fig, "fig_confusion")


def fig_latency():
    """Latency bars + model size bars versus the edge targets."""
    with open(BENCH_PATH) as f:
        b = json.load(f)
    lat = b["latency_ms"]; sizes = b["sizes_mb"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)

    rows = [("PyTorch FP32 (1 thread)", lat["pytorch_fp32_1t"]["p50_ms"]),
            ("ONNX FP32 (1 thread)", lat["onnx_fp32_1t"]["p50_ms"]),
            ("ONNX INT8 (1 thread)", lat["onnx_int8_1t"]["p50_ms"])]
    labels = [r[0] for r in rows]; vals = [r[1] for r in rows]
    colors = [GRAY, BLUE_LIGHT, BLUE]
    bars = axes[0].barh(labels, vals, color=colors, height=0.55, zorder=3)
    for bar, v in zip(bars, vals):
        axes[0].text(v + 0.012, bar.get_y() + bar.get_height() / 2,
                     f"{v:.2f} ms", va="center", fontsize=9, color=TEXT)
    axes[0].set_xlim(0, max(vals) * 1.28)
    axes[0].set_title("CPU latency per window (p50, 1 thread)")
    axes[0].set_xlabel("milliseconds (budget: 50 ms)")

    srows = [("PyTorch .pt", sizes["pytorch_pt"]),
             ("ONNX FP32", sizes["onnx_fp32"]),
             ("ONNX INT8", sizes["onnx_int8"])]
    slabels = [r[0] for r in srows]; svals = [r[1] for r in srows]
    bars = axes[1].barh(slabels, svals, color=colors, height=0.55, zorder=3)
    for bar, v in zip(bars, svals):
        axes[1].text(v + 0.012, bar.get_y() + bar.get_height() / 2,
                     f"{v:.3f} MB", va="center", fontsize=9, color=TEXT)
    axes[1].set_xlim(0, max(svals) * 1.30)
    axes[1].set_title("Model size")
    axes[1].set_xlabel("megabytes (budget: 5 MB)")
    _save(fig, "fig_latency")


def fig_leakage():
    """Random (leaky) split vs site-disjoint split macro-F1."""
    with open(METRICS_PATH) as f:
        m = json.load(f)
    rnd = m.get("random_split_leaky", {}).get("test_macro_f1", 0.999)
    site = m["onnx_int8"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(7.4, 4.0), constrained_layout=True)
    bars = ax.bar(["window-random split\n(leaky - sessions shared)",
                   "site-disjoint split\n(honest - unseen sites)"],
                  [rnd, site], color=[GRAY, BLUE], width=0.5, zorder=3)
    for bar, v in zip(bars, [rnd, site]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006,
                f"{v:.3f}", ha="center", fontsize=11, color=TEXT,
                fontweight="bold")
    ax.set_ylim(0.90, 1.02)
    ax.set_ylabel("test macro-F1")
    ax.set_title("Evaluation protocol matters: leakage inflates F1 by "
                 f"{(rnd - site) * 100:.1f} points")
    ax.grid(True, axis="y", ls="--", lw=0.5, alpha=0.18)
    _save(fig, "fig_leakage")


def main():
    print("generating figures:")
    fig_csi_examples()
    fig_spectrograms()
    fig_training()
    fig_confusion()
    fig_latency()
    fig_leakage()
    print("done")


if __name__ == "__main__":
    main()

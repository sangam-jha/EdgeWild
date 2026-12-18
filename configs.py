"""EdgeWILD shared configuration.

Every module imports its constants from here so the data generator, the
training pipeline, the ONNX export and the live demo always agree on the
signal model geometry.
"""
import os

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# RF / CSI signal model (physics constants)
# ---------------------------------------------------------------------------
C_LIGHT = 299_792_458.0          # speed of light, m/s
FC = 5.18e9                      # carrier: 802.11ac channel 36 (5.18 GHz)
LAMBDA = C_LIGHT / FC            # wavelength ~ 5.79 cm
N_SUB = 30                       # CSI subcarriers (Intel 5300 style, 30 of 64)
SUB_SPACING = 1.25e6             # subcarrier spacing of the CSI report (Hz)
FS = 250.0                       # CSI sampling rate after decimation (Hz)
WIN = 512                        # samples per inference window (2.048 s)
NYQUIST = FS / 2.0               # 125 Hz -> covers Doppler of walk/run/animal

# ---------------------------------------------------------------------------
# Classification task
# ---------------------------------------------------------------------------
CLASSES = ["empty", "human_walk", "human_run", "animal"]
N_CLASSES = len(CLASSES)
ALERT_CLASS = "animal"           # the class that raises a wildlife alert
CLASS_LABELS = {                 # human-friendly display names
    "empty": "Empty (no motion)",
    "human_walk": "Human - walking",
    "human_run": "Human - running",
    "animal": "Animal (quadruped)",
}

# ---------------------------------------------------------------------------
# Dataset topology -- the leakage-safe split is defined over SITES, not windows
# ---------------------------------------------------------------------------
N_SITES = 16
TRAIN_SITES = list(range(1, 13))   # sites 1-12
VAL_SITES = [13, 14]               # sites 13-14
TEST_SITES = [15, 16]              # sites 15-16 (never seen during training)
SESSIONS_PER_SITE_CLASS = 10       # one session = one subject in one site
WINDOWS_PER_SESSION = 16           # 2.048 s windows per session

# ---------------------------------------------------------------------------
# Paths (repo-relative)
# ---------------------------------------------------------------------------
REPO = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(REPO, "data")
MODEL_DIR = os.path.join(REPO, "models")
RESULTS_DIR = os.path.join(REPO, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

for _d in (DATA_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# Preprocessed feature files (float16, memory-mapped at train time)
X_ALL_PATH = os.path.join(DATA_DIR, "csi_features_all.npy")
Y_ALL_PATH = os.path.join(DATA_DIR, "labels_all.npy")
SITE_ALL_PATH = os.path.join(DATA_DIR, "sites_all.npy")
META_PATH = os.path.join(DATA_DIR, "meta.json")
VIZ_PATH = os.path.join(DATA_DIR, "viz_examples.npz")

# Model artefacts
PT_PATH = os.path.join(MODEL_DIR, "edgewild_cnn.pt")
ONNX_FP32_PATH = os.path.join(MODEL_DIR, "edgewild_cnn_fp32.onnx")
ONNX_INT8_PATH = os.path.join(MODEL_DIR, "edgewild_cnn_int8.onnx")
MODEL_CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.json")

# Results
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
BENCH_PATH = os.path.join(RESULTS_DIR, "benchmark.json")
HISTORY_PATH = os.path.join(RESULTS_DIR, "training_history.json")

N_CHANNELS = 2 * N_SUB           # amplitude (30) + phase-difference (30)


def describe() -> dict:
    return {
        "fc_hz": FC, "lambda_m": LAMBDA, "n_subcarriers": N_SUB,
        "fs_hz": FS, "window_samples": WIN, "window_seconds": WIN / FS,
        "classes": CLASSES, "alert_class": ALERT_CLASS,
        "n_channels": N_CHANNELS,
        "sites": {"train": TRAIN_SITES, "val": VAL_SITES, "test": TEST_SITES},
    }

"""Generate the EdgeWILD synthetic CSI feature dataset.

Layout of the pool (the leakage story lives here):

  pool = 16 sites x 4 classes x 10 sessions x 16 windows = 10,240 windows

  * one session  = one subject (gait parameters) in one site
  * one window   = 2.048 s of 60-channel preprocessed features
  * site-disjoint split: train sites 1-12, val 13-14, test 15-16
  * random split (leaky, for the comparison figure): window-random 75/25

Everything is written once as float16 .npy files; training memory-maps them.
"""
import json
import numpy as np

from configs import (SEED, N_SITES, TRAIN_SITES, VAL_SITES, TEST_SITES,
                     SESSIONS_PER_SITE_CLASS, WINDOWS_PER_SESSION,
                     CLASSES, N_CHANNELS, WIN, X_ALL_PATH, Y_ALL_PATH,
                     SITE_ALL_PATH, META_PATH, VIZ_PATH, DATA_DIR,
                     describe)
from src.csiphys import Site, Subject, generate_window

N_POOL = N_SITES * len(CLASSES) * SESSIONS_PER_SITE_CLASS * WINDOWS_PER_SESSION


def main() -> None:
    root_rng = np.random.default_rng(SEED)

    X = np.zeros((N_POOL, N_CHANNELS, WIN), dtype=np.float16)
    y = np.zeros(N_POOL, dtype=np.int16)
    sites = np.zeros(N_POOL, dtype=np.int16)

    viz = {}          # one raw complex window per class, for the report
    idx = 0
    for site_id in range(1, N_SITES + 1):
        site_rng = np.random.default_rng(SEED * 1000 + site_id)
        site = Site(site_id, site_rng)
        for ci, cls in enumerate(CLASSES):
            for s in range(SESSIONS_PER_SITE_CLASS):
                subj_rng = np.random.default_rng(
                    SEED * 10_000_00 + site_id * 1_000 + ci * 100 + s)
                subject = Subject(cls, subj_rng)
                for w in range(WINDOWS_PER_SESSION):
                    win_rng = np.random.default_rng(
                        SEED * 100_000_000 + idx)     # window-level noise
                    t0 = float(w * WIN / 250.0 * 1.0) + 0.0
                    feats, H = generate_window(site, subject, win_rng, t0)
                    X[idx] = feats.astype(np.float16)
                    y[idx] = ci
                    sites[idx] = site_id
                    if cls not in viz and site_id in VAL_SITES:
                        viz[cls] = H
                    idx += 1
        print(f"site {site_id:2d}/{N_SITES} done ({idx} windows)", flush=True)

    assert idx == N_POOL, f"expected {N_POOL} windows, wrote {idx}"
    np.save(X_ALL_PATH, X)
    np.save(Y_ALL_PATH, y)
    np.save(SITE_ALL_PATH, sites)
    np.savez_compressed(VIZ_PATH, **{c: viz[c] for c in viz})

    meta = {
        **describe(),
        "n_windows": N_POOL,
        "window_counts": {
            "site-disjoint train": int(np.isin(sites, TRAIN_SITES).sum()),
            "site-disjoint val": int(np.isin(sites, VAL_SITES).sum()),
            "site-disjoint test": int(np.isin(sites, TEST_SITES).sum()),
        },
        "gait_profiles": {
            "human_walk": {"v_mps": "0.9-1.7", "f_step_hz": "1.6-2.2"},
            "human_run": {"v_mps": "2.2-3.1", "f_step_hz": "2.6-3.3"},
            "animal": {"v_mps": "1.4-2.1", "f_step_hz": "2.6-3.6",
                       "note": "four-beat quadruped gait, 4 leg reflectors"},
        },
        "doppler_hz": {
            "human_walk_max": round(2 * 1.7 / (299792458.0 / 5.18e9), 1),
            "human_run_max": round(2 * 3.1 / (299792458.0 / 5.18e9), 1),
            "animal_max": round(2 * 2.1 / (299792458.0 / 5.18e9), 1),
            "nyquist": 125.0,
        },
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    # quick label sanity printout
    for ci, cls in enumerate(CLASSES):
        print(f"  {cls:12s}: {(y == ci).sum()} windows")
    print(f"pool: {N_POOL} windows -> {DATA_DIR}")


if __name__ == "__main__":
    main()

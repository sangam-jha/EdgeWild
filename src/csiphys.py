"""Physics-inspired WiFi CSI synthesizer for EdgeWILD.

The generator models the complex baseband channel of a 2x1 OFDM link whose
line of sight crosses a monitored area. Each CSI window is the superposition
of three physical contributions:

1. Static multipath -- a fixed tap set (one dominant LOS tap + weaker NLOS
   taps with nanosecond-scale delays). This is the "site" (room + link
   geometry) and is constant for every window of that site.
2. Moving reflectors -- body parts of a subject crossing the area. Each part
   is a moving point reflector whose radial distance d_m(t) = d0 + v t +
   oscillatory gait terms. Its contribution
       beta_m(t) * exp(-j 4 pi d_m(t) / lambda) * exp(-j 2 pi f_k tau_m)
   produces (a) bulk Doppler at f_D = 2 v / lambda, (b) micro-Doppler
   sidebands at the gait frequency and its harmonics, and (c) gait envelope
   amplitude modulation. Different species/gaits are modeled with different
   speed, step frequency, radar cross-section (body size) and gait structure
   (biped vs four-beat quadruped).
3. Receiver impairments -- complex AWGN set by the site SNR, impulsive
   spikes (the motivation for the Hampel filter), slow AGC drift and a
   per-window carrier phase offset.

This is deliberately a *proxy* dataset: it is honest about being synthetic,
and every parameter range is documented in the report. Its purpose is to
prove the end-to-end pipeline (signal processing -> model -> INT8 edge
runtime -> real-time alerting), not to claim wildlife-detection accuracy on
field data.
"""
import numpy as np

from configs import (C_LIGHT, FC, LAMBDA, N_SUB, SUB_SPACING, FS, WIN,
                     CLASSES)

# Subcarrier baseband offsets f_k (Hz), centered on the carrier
SUB_FREQS = (np.arange(N_SUB) - (N_SUB - 1) / 2.0) * SUB_SPACING

# Doppler factor: radial velocity v (m/s) -> Doppler shift (Hz)
DOPPLER_PER_MS = 2.0 / LAMBDA  # ~34.6 Hz per m/s at 5.18 GHz

# ---------------------------------------------------------------------------
# Gait profiles (domain randomization ranges, sampled per session)
#   v         torso radial speed range (m/s)
#   f_step    step frequency range (Hz)
#   rcs       body radar-cross-section scale relative to a human torso
#   n_parts   number of modeled moving reflectors (torso + limbs)
#   limb_v    limb peak radial velocity as a fraction of torso speed
#   env_depth depth of the gait envelope amplitude modulation
#   harmonics number of gait harmonics in the limb oscillation
# ---------------------------------------------------------------------------
GAIT_PROFILES = {
    "empty": None,
    "human_walk": dict(v=(0.9, 1.7), f_step=(1.6, 2.2), rcs=(0.8, 1.2),
                       n_parts=3, limb_v=(0.35, 0.6), env_depth=(0.10, 0.20),
                       harmonics=1),
    "human_run": dict(v=(2.2, 3.1), f_step=(2.6, 3.3), rcs=(1.0, 1.4),
                      n_parts=3, limb_v=(0.6, 1.0), env_depth=(0.20, 0.35),
                      harmonics=2),
    "animal": dict(v=(1.4, 2.1), f_step=(2.6, 3.6), rcs=(0.30, 0.55),
                   n_parts=5, limb_v=(0.5, 0.85), env_depth=(0.25, 0.45),
                   harmonics=3),
}


class Site:
    """A simulated deployment site: one room + one transmitter/receiver pair.

    The static channel, the subcarrier calibration error and the receiver
    SNR are fixed per site, so every window recorded at a site shares that
    site's static signature. The leakage-safe evaluation split is defined
    over sites.
    """

    def __init__(self, site_id: int, rng: np.random.Generator):
        self.site_id = site_id
        n_taps = int(rng.integers(4, 8))
        # Rician-ish taps: strong quasi-LOS first tap + weaker NLOS taps
        alpha = 0.25 * (rng.standard_normal(n_taps) +
                        1j * rng.standard_normal(n_taps))
        alpha[0] += 1.0 + 0.4j
        self.alpha = alpha
        self.tau = rng.uniform(0.0, 60e-9, size=n_taps)  # 0..60 ns spread
        # Static per-subcarrier response H0[k] (complex, N_SUB)
        self.H0 = np.sum(
            alpha[:, None] * np.exp(-2j * np.pi * np.outer(self.tau, SUB_FREQS)),
            axis=0)
        # Per-subcarrier calibration/gain error of the radio front end
        self.sub_gain = np.exp(0.08 * rng.standard_normal(N_SUB) +
                               0.1j * rng.standard_normal(N_SUB))
        self.snr_db = rng.uniform(14.0, 26.0)

    @property
    def noise_power(self) -> float:
        """AWGN power relative to the average static path power."""
        p_signal = float(np.mean(np.abs(self.H0) ** 2))
        return p_signal / (10 ** (self.snr_db / 10.0))


class Subject:
    """A moving subject (or the absence of one) sampled from a gait profile.

    One Subject instance == one recording session: the gait parameters are
    drawn once and shared by every window of the session, which is exactly
    why windows must never be split randomly across train/test.
    """

    def __init__(self, label: str, rng: np.random.Generator):
        self.label = label
        prof = GAIT_PROFILES[label]
        if prof is None:                     # empty scene
            self.parts = []
            return
        self.v = rng.uniform(*prof["v"])
        self.f_step = rng.uniform(*prof["f_step"])
        self.rcs = rng.uniform(*prof["rcs"])
        n_parts = prof["n_parts"]
        limb_v = rng.uniform(*prof["limb_v"]) * self.v
        env_depth = rng.uniform(*prof["env_depth"])
        harm = prof["harmonics"]
        parts = []
        for m in range(n_parts):
            if m == 0:
                # torso: dominant reflector, deep path, small envelope ripple
                gain = self.rcs
                d0 = rng.uniform(4.0, 10.0)
                tau = rng.uniform(20e-9, 120e-9)
                parts.append(dict(gain=gain, d0=d0, tau=tau,
                                  v_osc=[], env_amp=0.35 * env_depth,
                                  env_freq=self.f_step,
                                  psi=rng.uniform(0, 2 * np.pi)))
            else:
                # limbs: weaker reflectors oscillating around the torso gait.
                # A quadruped (animal) gets 4 legs whose lateral phases are
                # spread roughly over a cycle -- the four-beat gait signature.
                frac = limb_v * rng.uniform(0.7, 1.3)
                v_osc = [(frac / h) if h == 1 else (frac / h * rng.uniform(0.4, 0.8))
                         for h in range(1, harm + 1)]
                if label == "animal":
                    phase = 2 * np.pi * m / n_parts   # four-beat spread
                else:
                    phase = rng.uniform(0, 2 * np.pi)
                parts.append(dict(
                    gain=self.rcs * rng.uniform(0.25, 0.5),
                    d0=rng.uniform(4.0, 10.0) + rng.uniform(-0.4, 0.4),
                    tau=rng.uniform(20e-9, 120e-9),
                    v_osc=v_osc, phase=phase,
                    env_amp=env_depth * rng.uniform(0.8, 1.5),
                    env_freq=self.f_step * (1 if label != "animal" else rng.uniform(0.95, 1.3)),
                    psi=rng.uniform(0, 2 * np.pi)))
        self.parts = parts


def csi_matrix(site: Site, subject: Subject, t_rel: np.ndarray,
               rng: np.random.Generator, impairments: bool = True,
               cfo_phase: float | None = None) -> np.ndarray:
    """Complex CSI matrix (N_SUB, len(t_rel)) at times t_rel (s, relative
    to the subject's motion start). Used both by the dataset generator
    (impairments=True) and by the live stream simulator (continuous t_rel,
    scenario-fixed CFO phase)."""
    n = len(t_rel)
    # 1) static multipath + front-end calibration
    H = np.outer(site.sub_gain * site.H0, np.ones(n))          # (N_SUB, n)

    # 2) moving reflectors
    for p in subject.parts:
        d = p["d0"] + subject.v * t_rel
        for h, vosc in enumerate(p["v_osc"], start=1):
            f = h * subject.f_step
            d = d + (vosc / (2 * np.pi * f)) * np.sin(
                2 * np.pi * f * t_rel + p.get("phase", 0.0))
        env = 1.0 + p["env_amp"] * np.cos(
            2 * np.pi * p["env_freq"] * t_rel + p["psi"])
        sub_phase = np.exp(-2j * np.pi * p["tau"] * SUB_FREQS)  # (N_SUB,)
        doppler = np.exp(-4j * np.pi * d / LAMBDA)              # (n,)
        H += p["gain"] * env[None, :] * np.outer(sub_phase, doppler)

    # 3) receiver impairments -------------------------------------------
    sigma = np.sqrt(site.noise_power / 2.0)
    H += sigma * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    if impairments:
        # per-window carrier phase offset (CFO residue)
        cfo = rng.uniform(0, 2 * np.pi) if cfo_phase is None else cfo_phase
        H *= np.exp(1j * cfo)
        # impulsive spikes (packet-level glitches -> motivates Hampel)
        if rng.random() < 0.35:
            for _ in range(int(rng.integers(1, 4))):
                k = int(rng.integers(0, N_SUB))
                i = int(rng.integers(0, n))
                H[k, i] += (rng.random() + 3j) * 6 * sigma * rng.choice([-1, 1])
        # slow AGC drift shared across subcarriers
        if rng.random() < 0.5:
            walk = np.cumsum(rng.standard_normal(n)) * 2e-4
            drift = 1.0 + 0.02 * walk / (np.abs(walk).max() + 1e-9)
            H *= drift[None, :]
    return H


def _window_csi(site: Site, subject: Subject, rng: np.random.Generator,
                t0: float) -> np.ndarray:
    """Simulate one WIN-sample complex CSI matrix, shape (N_SUB, WIN)."""
    t_rel = np.arange(WIN) / FS
    return csi_matrix(site, subject, t_rel, rng, impairments=True)


def csi_to_features(H: np.ndarray) -> np.ndarray:
    """Complex CSI matrix (N_SUB, WIN) -> model features (60, WIN).

    Channel 0..29   : z-scored amplitude |H|
    Channel 30..59  : z-scored first-order phase difference (kills the static
                      phase, exposes Doppler; standard CSI preprocessing)
    """
    amp = np.abs(H)
    phase = np.angle(H)
    dphase = np.diff(phase, axis=1, prepend=phase[:, :1])

    def z(x):
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        return (x - mu) / (sd + 1e-8)

    return np.concatenate([z(amp), z(dphase)], axis=0).astype(np.float32)


def generate_window(site: Site, subject: Subject,
                    rng: np.random.Generator, t0: float):
    """Generate one window. Returns (features (60, WIN) float32, raw H)."""
    H = _window_csi(site, subject, rng, t0)
    return csi_to_features(H), H

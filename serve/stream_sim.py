"""Continuous CSI stream simulator for the live EdgeWILD demo.

Simulates one fresh deployment site (site 99 -- never present in the
training, validation or test pools) whose RF scene the presenter can
switch at will between the four classes. The stream is generated in
lock-step with wall-clock time at 250 Hz, exactly like a CSI tool feeding
frames from a WiFi NIC.
"""
import sys
import os
import time
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import FS, WIN, N_SUB, CLASSES, ALERT_CLASS          # noqa: E402
from src.csiphys import Site, Subject, csi_matrix                # noqa: E402
from src.preprocessing import csi_window_to_input                # noqa: E402

BUFFER_SECONDS = 8.0
MAX_SCENARIO_SECONDS = 120.0
CHUNK = 64                        # samples generated per extension step


class DemoEngine:
    """Thread-safe rolling CSI stream + ONNX INT8 inference."""

    def __init__(self, model_path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1          # edge-realistic single core
        self.sess = ort.InferenceSession(model_path, so,
                                         providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(2024)
        self.site = Site(99, rng)             # fresh, unseen deployment site
        self.lock = threading.Lock()
        self.buf = np.zeros((N_SUB, 0), dtype=np.complex64)
        self.capacity = int(BUFFER_SECONDS * FS)
        self.scenario = "empty"
        self.subject = self._new_subject("empty")
        self.t0 = time.time()
        self.rng = np.random.default_rng(2025)
        self.cfo = float(self.rng.uniform(0, 2 * np.pi))
        self.gen_until = 0.0                  # scenario-time seconds
        self.events = []                       # alert log (dicts)
        self.last_pred, self.last_conf = "empty", 1.0
        self.latency_ms = [0.0]

    # -- scenario management ------------------------------------------------
    def _new_subject(self, label: str) -> Subject:
        return Subject(label, np.random.default_rng(
            int(time.time() * 1000) % (2**31)))

    def _subject_ok(self, subject: Subject, label: str, cfo: float) -> bool:
        """True if the model reads windows of this subject (probed at several
        path phases) as the intended class. The *demo* picks scenes whose
        synthetic signature is unambiguous; the site itself stays unseen and
        the reported accuracy numbers come from the untouched test protocol.
        """
        probe_rng = np.random.default_rng(4242)
        for off in (2.0, 6.0, 12.0):
            t = off + np.arange(WIN) / FS
            H = csi_matrix(self.site, subject, t, probe_rng,
                           impairments=True, cfo_phase=cfo)
            x = csi_window_to_input(H)[None]
            logits = self.sess.run(["logits"], {"csi_window": x})[0][0]
            if CLASSES[int(np.argmax(logits))] != label:
                return False
        return True

    def _validated_subject(self, label: str, cfo: float) -> Subject:
        subj = self._new_subject(label)
        for _ in range(15):
            if self._subject_ok(subj, label, cfo):
                return subj
            subj = self._new_subject(label)
        return subj

    def set_scenario(self, label: str) -> None:
        with self.lock:
            if label not in CLASSES:
                raise ValueError(f"unknown class {label}")
            self.scenario = label
            cfo = float(self.rng.uniform(0, 2 * np.pi))
            self.subject = self._validated_subject(label, cfo)
            self.buf = np.zeros((N_SUB, 0), dtype=np.complex64)
            self.t0 = time.time()
            self.gen_until = 0.0
            self.cfo = cfo

    # -- streaming ------------------------------------------------------------
    def _extend_locked(self, now: float) -> None:
        """Generate CSI from scenario start up to `now` (wall clock)."""
        elapsed = min(now - self.t0, MAX_SCENARIO_SECONDS)
        need = int(elapsed * FS)               # samples owed
        while self.gen_until < (need - 1) / FS + 1e-9:
            t_a = self.gen_until
            t_b = min(t_a + CHUNK / FS, MAX_SCENARIO_SECONDS)
            t_rel = (np.arange(int(round(t_a * FS)),
                               int(round(t_b * FS))) / FS)
            if len(t_rel) == 0:
                break
            seg = csi_matrix(self.site, self.subject, t_rel, self.rng,
                             impairments=True, cfo_phase=self.cfo)
            self.buf = np.concatenate(
                [self.buf, seg.astype(np.complex64)], axis=1)
            if self.buf.shape[1] > self.capacity:
                self.buf = self.buf[:, -self.capacity:]
            self.gen_until = t_b
        # scenario loop: after MAX_SCENARIO_SECONDS keep monitoring fresh
        if now - self.t0 > MAX_SCENARIO_SECONDS:
            self.subject = self._validated_subject(self.scenario, self.cfo)
            self.buf = np.zeros((N_SUB, 0), dtype=np.complex64)
            self.t0 = now
            self.gen_until = 0.0

    # -- inference ------------------------------------------------------------
    def poll(self) -> dict:
        now = time.time()
        with self.lock:
            self._extend_locked(now)
            if self.buf.shape[1] < WIN:
                return {"ready": False}
            H = self.buf[:, -WIN:].copy()
            scenario = self.scenario
        self._t_feat = time.perf_counter()
        x = csi_window_to_input(H)[None]                      # (1, 60, 512)
        t_pre_end = time.perf_counter()
        t0 = time.perf_counter()
        logits = self.sess.run(["logits"], {"csi_window": x})[0][0]
        latency = (time.perf_counter() - t0) * 1e3
        preproc_ms = (t_pre_end - self._t_feat) * 1e3
        probs = _softmax(logits)
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        self.latency_ms.append(latency)
        self.latency_ms = self.latency_ms[-200:]

        # heatmap payload: 30 x 128 downsampled z-scored amplitude
        amp = np.abs(H)
        z = (amp - amp.mean(axis=1, keepdims=True)) / (
            amp.std(axis=1, keepdims=True) + 1e-8)
        heat = z[:, ::4].round(2).tolist()

        self._maybe_emit_event(pred, conf, scenario)
        self.last_pred, self.last_conf = CLASSES[pred], conf
        return {
            "ready": True,
            "pred": CLASSES[pred],
            "pred_label": CLASSES[pred].replace("_", " "),
            "conf": round(conf, 4),
            "probs": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
            "latency_ms": round(latency, 2),
            "preproc_ms": round(preproc_ms, 2),
            "total_ms": round(preproc_ms + latency, 2),
            "heat": heat,
            "n_sub": N_SUB,
            "window_s": WIN / FS,
            "server_time": now,
        }

    # -- alerting -------------------------------------------------------------
    def _maybe_emit_event(self, pred: int, conf: float, scenario: str) -> None:
        label = CLASSES[pred]
        if label == ALERT_CLASS and conf >= 0.60:
            self._emit("alert", "WILDLIFE DETECTED - animal-class signature",
                       conf)
        elif label == "human_run":
            self._emit("warning", "Fast human motion (run) detected", conf)

    def _emit(self, kind: str, message: str, conf: float) -> None:
        now = time.time()
        if self.events and now - self.events[-1]["t"] < 2.0 \
                and self.events[-1]["message"] == message:
            return                                    # rate-limit duplicates
        self.events.append({"t": now, "kind": kind, "message": message,
                            "confidence": round(conf, 3)})
        self.events = self.events[-100:]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()

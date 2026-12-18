# EdgeWILD — 60-Second Demo Video Script

Goal: in one minute, a reviewer sees the problem, the live system, the
wildlife alert firing, and the edge numbers — in that order.
Recording: 1280x800 or larger, dashboard already open, clock visible.

---

**0:00 – 0:08 — The problem, one sentence.**
Screen: report cover or the dashboard header.
Voice-over: "Monitoring wildlife without touching the animal — no
camera, no collar. EdgeWILD senses motion through the WiFi signals that
already fill the air."

**0:08 – 0:18 — The system is alive.**
Screen: dashboard in `empty` scene. Point at the spectrogram.
V/O: "This is a live RF channel: thirty WiFi subcarriers, streamed at
250 hertz into a two-second analysis window. The scene is empty — the
verdict reads EMPTY, and the banner stays all-clear."

**0:18 – 0:28 — A human walks in.**
Click `Human – walking`. Wait ~3 s for the banner to flip.
V/O: "A person walks through the sensing volume. The Doppler ripple
appears across every subcarrier, and within one window the classifier
switches to HUMAN, WALKING — high confidence."

**0:28 – 0:40 — The wildlife alert.**
Click `Animal (quadruped)`. Wait for the blinking red banner.
V/O: "Now a quadruped — the gait signature is weaker and faster. The
banner flips to WILDLIFE PRESENT, and the event is logged with its
confidence and timestamp. This is the alert path a field gateway would
forward over MQTT."

**0:40 – 0:50 — The edge numbers.**
Point at the latency card and the header badges.
V/O: "All of this runs on a single CPU core: the model is INT8,
150 kilobytes, and a window is classified in a fraction of a
millisecond — half a percent of the fifty-millisecond budget."

**0:50 – 1:00 — The honest close.**
Screen: the report's evaluation table (or Figure 4).
V/O: "And the numbers are honest: the model is evaluated on deployment
sites it has never seen — ninety-four percent macro-F1 — with the leaky
split reported only to show what leakage inflation looks like. EdgeWILD:
the full WILDSAFE workload, end to end."

---

Cut checklist before recording:
- [ ] dashboard open, `empty` scene active, at least one event in the log
- [ ] latency card showing live numbers
- [ ] window width ≥ 1280 px (spectrogram stays smooth)
- [ ] terminal visible with `python serve/app.py` (shows single process)
- [ ] demo rehearsed once end-to-end; scenario switches take ~2 s to land

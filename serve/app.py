"""EdgeWILD live demo -- Flask inference API + Vue dashboard.

Run:  python serve/app.py      ->  http://127.0.0.1:5000

Endpoints
  GET  /                the dashboard (Vue 3, served from /static)
  GET  /api/predict     latest window classification + CSI heatmap
  POST /api/scenario    {"class": "empty|human_walk|human_run|animal"}
  GET  /api/scenario    current simulated scene
  GET  /api/events      alert log
  GET  /api/meta        model + deployment facts
"""
import os
import sys
import time

from flask import Flask, jsonify, send_from_directory, request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import (CLASSES, CLASS_LABELS, ALERT_CLASS, FS, WIN,   # noqa
                     N_SUB, ONNX_INT8_PATH, MODEL_CONFIG_PATH)
from serve.stream_sim import DemoEngine

app = Flask(__name__)
engine = DemoEngine(ONNX_INT8_PATH)


@app.get("/")
def index():
    # The dashboard is plain HTML+Vue, served as a static file so that
    # Vue's {{ }} interpolation is not hijacked by Jinja2.
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/predict")
def predict():
    return jsonify(engine.poll())


@app.post("/api/scenario")
def set_scenario():
    body = request.get_json(force=True, silent=True) or {}
    label = body.get("class", "")
    if label not in CLASSES:
        return jsonify({"ok": False,
                        "error": f"class must be one of {CLASSES}"}), 400
    engine.set_scenario(label)
    return jsonify({"ok": True, "class": label})


@app.get("/api/scenario")
def get_scenario():
    return jsonify({"class": engine.scenario})


@app.get("/api/events")
def events():
    return jsonify({"events": engine.events[-50:]})


@app.get("/api/meta")
def meta():
    import json
    cfg = {}
    if os.path.exists(MODEL_CONFIG_PATH):
        with open(MODEL_CONFIG_PATH) as f:
            cfg = json.load(f)
    size_kb = os.path.getsize(ONNX_INT8_PATH) / 1024
    return jsonify({
        "classes": CLASSES,
        "labels": CLASS_LABELS,
        "alert_class": ALERT_CLASS,
        "fs_hz": FS,
        "window_s": WIN / FS,
        "n_subcarriers": N_SUB,
        "model": {
            "file": os.path.basename(ONNX_INT8_PATH),
            "size_kb": round(size_kb, 1),
            "quantization": "INT8 static PTQ (QDQ, per-channel weights)",
            "runtime": "ONNX Runtime CPU",
            "input": "60 x 512 (amplitude + phase-difference)",
        },
        "config": cfg,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"EdgeWILD demo -> http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, threaded=True)

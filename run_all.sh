#!/usr/bin/env bash
# EdgeWILD one-command pipeline: data -> train -> INT8 -> eval -> bench
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/6 generating synthetic CSI pool =="
python -m src.generate_data

echo "== 2/6 training (site-disjoint protocol) =="
python -m src.train --protocol site

echo "== 3/6 training (random split, for the leakage comparison) =="
python -m src.train --protocol random

echo "== 4/6 exporting ONNX FP32 + INT8 PTQ =="
python -m src.export_onnx

echo "== 5/6 evaluating FP32/INT8 on unseen sites =="
python -m src.evaluate

echo "== 6/6 edge latency/size benchmark =="
python -m src.benchmark

echo "== figures =="
python -m src.make_figures

echo "All done. Launch the live demo:  python serve/app.py"

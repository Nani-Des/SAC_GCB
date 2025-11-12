#!/usr/bin/env bash
set -euo pipefail
IN=datasets
OUT_PRE=artifacts/preprocessed
OUT_G=artifacts/graphs

python tools/preprocess.py --in "$IN" --out "$OUT_PRE" --workers "${WORKERS:-8}"
python tools/build_graphs.py --in "$OUT_PRE" --out "$OUT_G" --cosine_thresh 0.85 --topk 20
python train.py --graphs "$OUT_G" --folds 5 --epochs "${EPOCHS:-30}" --batch "${BATCH:-8}" --lr "${LR:-1e-3}"

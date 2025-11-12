# SAC-GCB Repro Pack

This pack gives you a **drop‑in, 4‑stage pipeline** to reproduce the paper's experiments with your folder layout:

```
datasets/
  benign/
  malware/
```

## Contents
- `tools/preprocess.py` — Stage 1: Androguard-based opcode extraction, API calls, permissions, and basic-block CFG export per APK.
- `tools/build_graphs.py` — Stage 2: Build per‑APK graphs (semantic G₁ & structural G₂) as PyTorch Geometric `Data` objects.
- `models/sac_gcb.py` — Stages 3–4: Dual‑channel GNN (GAT + SAGE), cross‑attention fusion, classifier.
- `train.py` — Training + 5‑fold CV (Accuracy/Precision/Recall/F1/ROC-AUC).
- `requirements.txt` — Minimal dependencies (CPU by default).
- `run_local.sh` — End‑to‑end local run helper (bash).
- `colab_steps.md` — Copypaste‑ready Colab guide.

> Tip: You can start with CPU-only to verify the pipeline, then switch to GPU for speed.

---

## Quickstart (Local, CPU-only)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Stage 1: preprocess
python tools/preprocess.py --in datasets --out artifacts/preprocessed --workers 8

# Stage 2: graphs
python tools/build_graphs.py --in artifacts/preprocessed --out artifacts/graphs --cosine_thresh 0.85 --topk 20

# Train (5-fold)
python train.py --graphs artifacts/graphs --folds 5 --epochs 30 --batch 8 --lr 1e-3
```

## Switching to GPU

1) Install a GPU build of PyTorch (pick one):
- CUDA 12.1: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
- CPU-only: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`

2) Install PyG wheels matching your Torch/CUDA version (example for Torch 2.4.0 + CUDA 12.1):
```bash
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric   -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

(See `colab_steps.md` for an auto-detect snippet.)

---

## Outputs

- `artifacts/preprocessed/<label>/<apk_id>/methods.json` (opcodes/apis per method)
- `artifacts/preprocessed/<label>/<apk_id>/permissions.json`
- `artifacts/preprocessed/<label>/<apk_id>/cfg.pkl` (basic-block CFG)
- `artifacts/index.csv` (master list with labels/paths)
- `artifacts/graphs/<apk_id>/G1_semantic.pt` (PyG Data)
- `artifacts/graphs/<apk_id>/G2_structural.pt` (PyG Data)

---

### Notes

- Default semantic features use TF‑IDF + TruncatedSVD (128‑D). For the exact paper flavor, pass `--encoder gcb` in `build_graphs.py` to use GraphCodeBERT (requires `transformers`, see the file header).
- Structural graph uses basic blocks and NetworkX dominator analysis to mark control‑critical blocks.
- The training script is compact by design and can be extended with more regularizers/ablations.

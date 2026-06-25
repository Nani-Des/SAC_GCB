# SAC-GCB Repro Pack

Reproducible 4-stage pipeline to reproduce the SAC‑GCB paper experiments: APK preprocessing → per‑APK graph construction → model training (dual‑channel GNN with cross‑attention) → evaluation (k‑fold CV). Designed for offline datasets (benign / malware) and PyTorch Geometric (PyG).

What this is
- End‑to‑end code for extracting semantic and structural graphs from APKs, converting them to PyG Data objects, training a dual‑channel GNN (GAT + GraphSAGE) with cross‑attention fusion, and producing 5‑fold CV metrics (Accuracy / Precision / Recall / F1 / ROC‑AUC).
- Intended audience: researchers and engineers who want to reproduce or extend SAC‑GCB experiments on Android APK corpora.

Quick project map
```
tools/preprocess.py        # Stage 1 — Androguard extraction: opcodes, APIs, permissions, CFG
tools/build_graphs.py     # Stage 2 — Build semantic (G1) and structural (G2) PyG Data objects
models/sac_gcb.py         # Model: dual-channel GNN, fusion, classifier
train.py                  # Training script with k-fold CV and logging
run_local.sh              # Convenience wrapper to run the 3 main stages locally
colab_steps.md            # Copy-paste guide for running on Google Colab
requirements.txt          # Minimal Python deps (CPU by default)
artifacts/                # generated outputs (preprocessed, graphs, indexes)
```

Prerequisites
- Linux / macOS (large-scale APK processing is easier on Linux)
- Python 3.10+ (3.11 tested)
- Java JDK (required by Androguard / APK processing)
- Node: not required
- Recommended hardware:
  - CPU-only: 16+ GB RAM, many cores for parallel preprocess
  - GPU for training: NVIDIA with CUDA (if training on large graphs or batches)

Dataset layout
Create this layout before running:
```
datasets/
  benign/
    <apk_id>.apk
  malware/
    <apk_id>.apk
```
The scripts expect `datasets/` as the top-level input path by default.

Install (CPU quick setup)
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install (GPU + PyG)
1. Install a PyTorch build matching your CUDA:
```bash
# example: Torch 2.4.0 + CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```
2. Install PyG wheels matching your Torch/CUDA:
```bash
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```
If you use a different Torch/CUDA version, pick the appropriate PyG wheel index from https://pytorch-geometric.com.

End-to-end local run (CPU example)
```
# Stage 1: preprocess APKs -> artifacts/preprocessed
python tools/preprocess.py --in datasets --out artifacts/preprocessed --workers 8

# Stage 2: build graphs -> artifacts/graphs
python tools/build_graphs.py --in artifacts/preprocessed --out artifacts/graphs --cosine_thresh 0.85 --topk 20

# Stage 3: train (5-fold CV)
python train.py --graphs artifacts/graphs --folds 5 --epochs 30 --batch 8 --lr 1e-3
```

What each stage does (technical)
- Stage 1 — tools/preprocess.py
  - Uses Androguard to disassemble APKs, extracts method-level opcodes, API calls, permissions, and basic‑block CFGs.
  - Exports per-APK artifacts:
    - `methods.json` (opcodes/APIs per method)
    - `permissions.json`
    - `cfg.pkl` (basic-block CFG)
  - Parallelized via `--workers N`. Output placed under `artifacts/preprocessed/<label>/<apk_id>/`.

- Stage 2 — tools/build_graphs.py
  - Builds two graph channels:
    - G1 (semantic): nodes = methods/messages, features = TF‑IDF (configurable TruncatedSVD to 128D) or GraphCodeBERT encoder (`--encoder gcb`) when transformers installed.
    - G2 (structural): nodes = basic blocks, edges derived from CFG and dominator analysis (mark control‑critical blocks).
  - Options:
    - `--cosine_thresh` — threshold for semantic edge creation (default 0.85)
    - `--topk` — keep top‑k semantic neighbors per node (default 20)
    - Writes PyG `Data` objects: `G1_semantic.pt` and `G2_structural.pt` under `artifacts/graphs/<apk_id>/`.

- Stage 3 & 4 — models/sac_gcb.py + train.py
  - Model: two encoders (GAT for semantic, GraphSAGE for structural), cross‑attention fusion module, classifier head.
  - Training: `train.py` runs k‑fold CV (default 5), with per-fold checkpointing and basic metrics logging (accuracy, precision, recall, f1, roc_auc).
  - Implementation notes:
    - Training uses PyG DataLoaders and supports GPU if available.
    - `train.py` accepts `--graphs`, `--folds`, `--epochs`, `--batch`, `--lr`, `--seed`.

Outputs
- `artifacts/preprocessed/<label>/<apk_id>/methods.json`
- `artifacts/preprocessed/<label>/<apk_id>/permissions.json`
- `artifacts/preprocessed/<label>/<apk_id>/cfg.pkl`
- `artifacts/index.csv` — master list with labels and paths
- `artifacts/graphs/<apk_id>/G1_semantic.pt` (PyG Data)
- `artifacts/graphs/<apk_id>/G2_structural.pt` (PyG Data)
- `output_folds/` — per-fold training logs, models, and evaluation summaries

Command reference and important flags
- preprocess.py
  - `--in` (datasets path), `--out` (artifacts path), `--workers N`
- build_graphs.py
  - `--in` (preprocessed path), `--out` (graphs path), `--cosine_thresh`, `--topk`, `--encoder [tfidf|gcb]`
- train.py
  - `--graphs` (graphs path), `--folds`, `--epochs`, `--batch`, `--lr`, `--seed`

Reproducibility tips
- Use fixed seeds via `--seed` in `train.py`.
- Use CPU flow first to validate pipeline outputs (index CSV, sample `PyG` files) before enabling GPU training.
- Validate a small subset: set `--workers 1` and run preprocess on 10 APKs to confirm extraction.

Performance & scaling
- Preprocessing (Androguard) is IO and CPU bound; increase `--workers` to utilize cores.
- Graph building (TF‑IDF + SVD) requires RAM proportional to vocabulary; consider streaming or sharding if datasets are very large.
- Training benefits from GPUs; use PyG optimized kernels (torch-scatter, etc.) matched to Torch/CUDA.

Colab and emulated GPU
- See `colab_steps.md` for a ready sequence that detects GPU and installs compatible Torch/PyG wheels automatically.

Utilities
- `run_local.sh` — example wrapper to run preprocess → build_graphs → train with sane defaults. Inspect and adapt before running.

Troubleshooting
- Java/Androguard errors: ensure JDK is installed and `java` is on PATH.
- PyG wheel mismatch: if you get import errors from `torch_scatter`, reinstall PyG wheels matching your exact torch+cuda version.
- Out of Memory during TF‑IDF / SVD: reduce vocabulary or use smaller `--topk`/lower SVD dimension.
- Missing APKs or malformed APKs: preprocess will skip and log errors. Check `artifacts/preprocessed/<label>/<apk_id>/` for per‑APK logs.

Dependencies
- See `requirements.txt` for CPU minimal dependencies. Add PyTorch and PyG as needed for GPU training.

Status
- Reproducible and working for CPU experiments; GPU support provided via appropriate Torch/PyG installs.

Author
- Nani-Des — https://github.com/Nani-Des

If you want, I can:
- produce a minimal `.env` / config example (if any),
- create a small test dataset and a short script to validate the whole pipeline end‑to‑end on 5 APKs, or
- add a Dockerfile for reproducible CPU runs.

#!/usr/bin/env python
"""
Compact trainer with 5-fold CV. Batches paired G₁ and G₂ graphs per APK.
Metrics: Accuracy, Precision, Recall, F1 (macro), ROC-AUC.

Usage:
  python train.py --graphs artifacts/graphs --folds 5 --epochs 30 --batch 8 --lr 5e-4
"""
import argparse, os, json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch_geometric.data import Batch
from tqdm import tqdm

from models.sac_gcb import SACGCB

class PairGraphDataset(Dataset):
    def __init__(self, graphs_dir: Path, index_csv: Path):
        import csv, torch
        self.samples = []
        # index is in artifacts/index.csv (from preprocess stage)
        with open(index_csv, "r") as f:
            r = csv.DictReader(f)
            for row in r:
                apk_id = Path(row["methods"]).parents[1].name if row.get("methods") else None
                # Prefer folder name from graphs dir
                g_dir = graphs_dir / Path(row["methods"]).read_text() if False else graphs_dir / Path(row["methods"]).parts[-3]
                # Better: resolve apk_id by reading methods.json
                try:
                    # graphs are saved as graphs/<apk_id>/G1_semantic.pt
                    g1 = graphs_dir / Path(row["methods"]).parents[1].name / "G1_semantic.pt"
                    if not g1.exists():
                        # fallback: try by apk_id inside methods.json
                        import json
                        with open(row["methods"], "r") as f2:
                            js = json.load(f2)
                        g1 = graphs_dir / js["apk_id"] / "G1_semantic.pt"
                    g2 = g1.parent / "G2_structural.pt"
                    if g1.exists() and g2.exists():
                        self.samples.append({
                            "apk_id": g1.parent.name,
                            "g1": str(g1),
                            "g2": str(g2),
                            "y": int(row["label"]),
                        })
                except Exception:
                    continue
        self.y = np.array([s["y"] for s in self.samples], dtype=np.int64)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        g1 = torch.load(s["g1"])
        g2 = torch.load(s["g2"])
        y = torch.tensor(s["y"], dtype=torch.long)
        return g1, g2, y

def collate(batch):
    g1_list, g2_list, y_list = [], [], []
    for g1, g2, y in batch:
        g1_list.append(g1); g2_list.append(g2); y_list.append(y)
    return Batch.from_data_list(g1_list), Batch.from_data_list(g2_list), torch.stack(y_list)

def run_fold(train_idx, val_idx, dataset, args, device):
    train_loader = DataLoader(dataset, batch_size=args.batch, sampler=torch.utils.data.SubsetRandomSampler(train_idx), collate_fn=collate)
    val_loader   = DataLoader(dataset, batch_size=args.batch, sampler=torch.utils.data.SubsetRandomSampler(val_idx), collate_fn=collate)
    # infer input dims
    g1_sample, g2_sample, _ = next(iter(DataLoader(dataset, batch_size=1, collate_fn=collate)))
    model = SACGCB(g1_in_dim=g1_sample.x.size(-1), g2_in_dim=g2_sample.x.size(-1), dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val_f1 = 0.0
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for g1, g2, y in train_loader:
            g1, g2, y = g1.to(device), g2.to(device), y.to(device)
            opt.zero_grad()
            logits = model(g1, g2)
            loss = nn.CrossEntropyLoss()(logits, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        # eval
        model.eval()
        y_true, y_pred, y_proba = [], [], []
        with torch.no_grad():
            for g1, g2, y in val_loader:
                g1, g2, y = g1.to(device), g2.to(device), y.to(device)
                logits = model(g1, g2)
                proba = torch.softmax(logits, dim=1)[:,1]
                pred = logits.argmax(dim=1)
                y_true.extend(y.cpu().numpy().tolist())
                y_pred.extend(pred.cpu().numpy().tolist())
                y_proba.extend(proba.cpu().numpy().tolist())
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_proba)
        except Exception:
            auc = float("nan")
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_state = { "model": model.state_dict(), "metrics": {"acc":acc, "prec":prec, "rec":rec, "f1":f1, "auc":auc} }
        print(f"Epoch {epoch:03d} | loss {np.mean(losses):.4f} | val F1 {f1:.4f} acc {acc:.4f} auc {auc:.4f}")
    return best_state

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True, type=str)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs_dir = Path(args.graphs)
    pre_root = graphs_dir.parent / "preprocessed"
    index_csv = graphs_dir.parent / "index.csv"
    dataset = PairGraphDataset(graphs_dir, index_csv)

    if len(dataset) < args.folds:
        print("Not enough samples for the requested number of folds.")
        return

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(dataset)), dataset.y), start=1):
        print(f"\n=== Fold {fold}/{args.folds} ===")
        best = run_fold(train_idx, val_idx, dataset, args, device)
        fold_metrics.append(best["metrics"])

    # Summary
    def mean_std(key):
        arr = [m[key] for m in fold_metrics if not np.isnan(m[key])]
        return float(np.mean(arr)), float(np.std(arr))
    summary = { k: {"mean": mean_std(k)[0], "std": mean_std(k)[1]} for k in ["acc","prec","rec","f1","auc"] }
    os.makedirs("runs", exist_ok=True)
    with open("runs/metrics_summary.json", "w") as f:
        json.dump({"folds": fold_metrics, "summary": summary}, f, indent=2)
    print("\nSummary:", summary)

if __name__ == "__main__":
    main()

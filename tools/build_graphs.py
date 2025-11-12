#!/usr/bin/env python
"""
Stage 2 — Build per‑APK graphs for PyTorch Geometric.

Semantic graph G1: nodes = methods, features = 128‑D (default TF‑IDF + SVD), edges via cosine similarity (threshold + top‑k).
Structural graph G2: nodes = basic blocks from CFG, features = [degree, length, is_dominator], edges = CFG edges.

Optional: --encoder gcb to use GraphCodeBERT for method embeddings (requires `transformers`).

Usage:
  python tools/build_graphs.py --in artifacts/preprocessed --out artifacts/graphs --cosine_thresh 0.85 --topk 20
"""
import argparse, json, os, pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
import networkx as nx

def load_index(pre_dir: Path) -> List[Dict[str, Any]]:
    # index.csv is in artifacts/
    idx_csv = pre_dir.parent / "index.csv"
    if not idx_csv.exists():
        idx_csv = pre_dir / "index.csv"
    rows = []
    import csv
    with open(idx_csv, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("error"):
                continue
            rows.append(row)
    return rows

def build_opcode_corpus(rows) -> Tuple[List[str], List[str]]:
    """Return (apk_ids, documents) where each doc is space‑separated opcode mnemonics of all methods."""
    apk_ids, docs = [], []
    for row in rows:
        with open(row["methods"], "r") as f:
            js = json.load(f)
        toks = []
        for m in js["methods"]:
            toks.extend(m.get("mnemonics", [])[:256])
        apk_ids.append(js["apk_id"])
        docs.append(" ".join(toks))
    return apk_ids, docs

def compute_method_embeddings(methods_json: Dict[str, Any], encoder: str, tfidf_svd):
    """Return features [n_methods, feat_dim]."""
    if encoder == "gcb":
        try:
            from transformers import AutoTokenizer, AutoModel
            tok = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base")
            model = AutoModel.from_pretrained("microsoft/graphcodebert-base")
            # add Dalvik mnemonics as special tokens (does not hurt if already present)
            op_set = sorted({op for m in methods_json["methods"] for op in m.get("mnemonics", [])})
            tok.add_tokens(op_set, special_tokens=False)
            model.resize_token_embeddings(len(tok))
            model.eval()
            feats = []
            for m in methods_json["methods"]:
                text = " ".join(m.get("mnemonics", [])[:256])
                with torch.no_grad():
                    inp = tok(text, return_tensors="pt", truncation=True, max_length=256)
                    out = model(**inp).last_hidden_state.mean(dim=1)  # [1, hidden]
                feats.append(out.squeeze(0).cpu().numpy())
            feats = np.stack(feats, axis=0) if feats else np.zeros((0, 768), dtype=np.float32)
            return feats
        except Exception as e:
            print("Falling back to TFIDF+SVD embeddings due to:", e)
            encoder = "tfidf"
    # default TF‑IDF + SVD on a per‑APK basis (fit a tiny vectorizer per app)
    # For stability across apps, we accept that feature axes are local; the GNN is trained per-app for classification.
    corpus = [" ".join(m.get("mnemonics", [])[:256]) for m in methods_json["methods"]]
    if not corpus:
        return np.zeros((0, 128), dtype=np.float32)
    # Use provided global tfidf_svd to align dims
    X = tfidf_svd["vectorizer"].transform(corpus)
    Z = tfidf_svd["svd"].transform(X)
    Z = normalize(Z)
    return Z.astype(np.float32)

def fit_global_tfidf_svd(apk_ids, docs, dim=128):
    vec = TfidfVectorizer(min_df=2, max_df=0.95)
    X = vec.fit_transform(docs) if docs else None
    if X is None or X.shape[0] == 0:
        svd = TruncatedSVD(n_components=dim)
    else:
        n_comp = min(dim, min(X.shape) - 1) if min(X.shape) > 1 else 1
        svd = TruncatedSVD(n_components=n_comp)
        svd.fit(X)
    return {"vectorizer": vec, "svd": svd, "dim": svd.n_components if hasattr(svd, "n_components") else dim}

def build_semantic_graph(methods_json, cosine_thresh=0.85, topk=20, encoder="tfidf", tfidf_svd=None):
    feats = compute_method_embeddings(methods_json, encoder, tfidf_svd)
    n = feats.shape[0]
    if n == 0:
        return Data(x=torch.zeros((0, tfidf_svd["dim"]), dtype=torch.float32), edge_index=torch.zeros((2,0), dtype=torch.long), edge_attr=torch.zeros((0,1), dtype=torch.float32))
    # Nearest neighbors in cosine space
    nn = NearestNeighbors(n_neighbors=min(topk, n), metric="cosine")
    nn.fit(feats)
    distances, indices = nn.kneighbors(feats)  # distances in [0,2], cosine distance = 1 - cosine_similarity
    edges = []
    weights = []
    for i in range(n):
        for j, dist in zip(indices[i], distances[i]):
            if i == j: 
                continue
            sim = 1.0 - float(dist)
            if sim >= cosine_thresh:
                edges.append((i, j))
                weights.append(sim)
    if not edges:
        edge_index = torch.zeros((2,0), dtype=torch.long)
        edge_attr = torch.zeros((0,1), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(weights, dtype=torch.float32).view(-1,1)
    x = torch.from_numpy(feats.astype(np.float32))
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def build_structural_graph(cfg):
    # nodes: assign indices
    node_ids = [n["id"] for n in cfg["nodes"]]
    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    G = nx.DiGraph()
    G.add_nodes_from(range(len(node_ids)))
    # features
    lengths = np.zeros(len(node_ids), dtype=np.float32)
    for n in cfg["nodes"]:
        i = idx_map[n["id"]]
        lengths[i] = float(n.get("length", 0))
    # edges
    for u, v in cfg["edges"]:
        if u in idx_map and v in idx_map:
            G.add_edge(idx_map[u], idx_map[v])
    # degree features
    indeg = np.array([G.in_degree(i) for i in range(len(node_ids))], dtype=np.float32)
    outdeg = np.array([G.out_degree(i) for i in range(len(node_ids))], dtype=np.float32)
    # dominators (choose entry nodes with in_degree==0)
    is_dom = np.zeros(len(node_ids), dtype=np.float32)
    try:
        entries = [i for i in range(len(node_ids)) if G.in_degree(i) == 0]
        for s in entries:
            idoms = nx.immediate_dominators(G, s)
            for k in idoms.values():
                is_dom[k] = 1.0
    except Exception:
        pass
    X = np.stack([normalize(lengths.reshape(1,-1)).ravel() if lengths.sum() else lengths,
                  indeg, outdeg, is_dom], axis=1).astype(np.float32)
    # edge_index
    if G.number_of_edges() == 0:
        edge_index = torch.zeros((2,0), dtype=torch.long)
    else:
        edge_index = torch.tensor(list(G.edges()), dtype=torch.long).t().contiguous()
    data = Data(x=torch.from_numpy(X),
                edge_index=edge_index)
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, type=str, help="preprocessed root")
    ap.add_argument("--out", dest="out", required=True, type=str, help="graphs output root")
    ap.add_argument("--cosine_thresh", type=float, default=0.85)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--encoder", choices=["tfidf", "gcb"], default="tfidf", help="G1 method encoder")
    args = ap.parse_args()

    pre_root = Path(args.inp)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = load_index(pre_root)
    apk_ids, docs = build_opcode_corpus(rows)
    tfidf_svd = fit_global_tfidf_svd(apk_ids, docs, dim=128)

    for row in tqdm(rows):
        with open(row["methods"], "r") as f:
            methods_json = json.load(f)
        with open(row["cfg"], "rb") as f:
            cfg = pickle.load(f)
        G1 = build_semantic_graph(methods_json, cosine_thresh=args.cosine_thresh, topk=args.topk, encoder=args.encoder, tfidf_svd=tfidf_svd)
        G2 = build_structural_graph(cfg)
        # Save both
        app_out = out_root / methods_json["apk_id"]
        app_out.mkdir(parents=True, exist_ok=True)
        torch.save(G1, app_out / "G1_semantic.pt")
        torch.save(G2, app_out / "G2_structural.pt")
    # also write a tiny manifest
    with open(out_root / "manifest.json", "w") as f:
        json.dump({"encoder": args.encoder, "cosine_thresh": args.cosine_thresh, "topk": args.topk, "dim": tfidf_svd["dim"]}, f)
    print("Saved graphs to", out_root)

if __name__ == "__main__":
    main()

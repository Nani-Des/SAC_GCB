#!/usr/bin/env python
"""
Stage 1 — Preprocess APKs: extract opcode mnemonics per method, API calls, manifest permissions,
and build a basic-block CFG using Androguard. Handles multi-DEX APKs and skips APKs that fail parsing.

Usage:
  python tools/preprocess.py --in datasets --out artifacts/preprocessed --workers 8
"""
import argparse, os, sys, json, csv, traceback, multiprocessing as mp
from pathlib import Path
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
import networkx as nx

# Androguard
from androguard.misc import AnalyzeAPK

def list_apks(root: Path) -> List[Tuple[str, Path]]:
    items = []
    for label in ["benign", "malware"]:
        d = root / label
        if not d.exists():
            continue
        for p in d.rglob("*.apk"):
            items.append((label, p))
    return items

def extract_methods(d, dx) -> List[Dict[str, Any]]:
    methods = []
    for c in d.get_classes():
        clsname = c.get_name()
        for m in c.get_methods():
            try:
                if m.get_code() is None:
                    continue
                qname = f"{clsname}->{m.get_name()}{m.get_descriptor()}"
                bc = m.get_code().get_bc()
                mnemonics = []
                apis = []
                for insn in bc.get_instructions():
                    name = insn.get_name()
                    mnemonics.append(name)
                    if name.startswith("invoke-"):
                        try:
                            apis.append(insn.get_output())
                        except Exception:
                            pass
                methods.append({
                    "qname": qname,
                    "mnemonics": mnemonics,
                    "apis": apis,
                    "n_insn": len(mnemonics),
                })
            except Exception:
                continue
    return methods

def build_cfg(d, dx) -> Dict[str, Any]:
    G = nx.DiGraph()
    mid = 0
    for c in d.get_classes():
        for m in c.get_methods():
            try:
                if m.get_code() is None:
                    continue
                mx = dx.get_method(m)
                if mx is None:
                    continue
                if hasattr(mx, "get_basic_blocks"):
                    bb_list = list(mx.get_basic_blocks())
                else:
                    bb_list = []
                bb_id_map = {id(bb): i for i, bb in enumerate(bb_list)}
                for bb in bb_list:
                    node = f"m{mid}:b{bb_id_map[id(bb)]}"
                    blen = 0
                    try:
                        blen = sum(1 for _ in bb.get_instructions())
                    except Exception:
                        pass
                    G.add_node(node, method_index=mid, bb_index=bb_id_map[id(bb)], length=blen)
                for bb in bb_list:
                    src = f"m{mid}:b{bb_id_map[id(bb)]}"
                    childs = []
                    if hasattr(bb, "childs"):
                        try:
                            childs = [c[0] if isinstance(c, tuple) else c for c in bb.childs]
                        except Exception:
                            childs = []
                    elif hasattr(bb, "get_next"):
                        try:
                            childs = list(bb.get_next())
                        except Exception:
                            childs = []
                    for ch in childs:
                        if ch is None:
                            continue
                        dst = f"m{mid}:b{bb_id_map.get(id(ch), -1)}"
                        if dst.endswith(":-1"):
                            continue
                        G.add_edge(src, dst)
                mid += 1
            except Exception:
                continue
    return {
        "nodes": [{ "id": n, **G.nodes[n] } for n in G.nodes()],
        "edges": list(G.edges()),
    }

def extract_permissions(a) -> List[str]:
    try:
        perms = a.get_permissions() or []
        return sorted(set(perms))
    except Exception:
        return []

def process_one(args) -> Dict[str, Any]:
    label, apk_path, out_root = args
    apk_path = Path(apk_path)
    try:
        a, d, dx = AnalyzeAPK(str(apk_path))

        # Handle multi-DEX APKs
        if isinstance(d, list):
            d_list = d
            dx_list = dx if isinstance(dx, list) else [dx]
        else:
            d_list = [d]
            dx_list = [dx]

        pkg = a.get_package()
        ver = a.get_androidversion_code()
        apk_id = f"{pkg}_{ver}" if ver is not None else pkg.replace(".", "_")
        out_dir = Path(out_root) / label / apk_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Merge methods from all dex files
        all_methods = []
        for d_obj, dx_obj in zip(d_list, dx_list):
            all_methods.extend(extract_methods(d_obj, dx_obj))
        with open(out_dir / "methods.json", "w") as f:
            json.dump({"apk_id": apk_id, "package": pkg, "methods": all_methods}, f)

        # Permissions
        perms = extract_permissions(a)
        with open(out_dir / "permissions.json", "w") as f:
            json.dump({"apk_id": apk_id, "permissions": perms}, f)

        # Merge CFGs
        cfg_all = {"nodes": [], "edges": []}
        for d_obj, dx_obj in zip(d_list, dx_list):
            cfg_part = build_cfg(d_obj, dx_obj)
            cfg_all["nodes"].extend(cfg_part["nodes"])
            cfg_all["edges"].extend(cfg_part["edges"])
        import pickle
        with open(out_dir / "cfg.pkl", "wb") as f:
            pickle.dump(cfg_all, f)

        return {
            "apk_id": apk_id,
            "label": 1 if label == "malware" else 0,
            "methods": str(out_dir / "methods.json"),
            "permissions": str(out_dir / "permissions.json"),
            "cfg": str(out_dir / "cfg.pkl"),
            "apk_path": str(apk_path),
        }
    except Exception as e:
        # Log and skip gracefully
        sys.stderr.write(f"Error processing {apk_path}: {e}\n")
        return {
            "apk_id": Path(apk_path).stem,
            "label": 1 if label == "malware" else 0,
            "apk_path": str(apk_path),
            "error": str(e),
        }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, type=str)
    ap.add_argument("--out", dest="out", required=True, type=str)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    in_root = Path(args.inp)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    items = list_apks(in_root)
    if not items:
        print("No APKs found under", in_root, file=sys.stderr)
        sys.exit(1)

    tasks = [(label, path, out_root) for (label, path) in items]
    acc = []
    with mp.Pool(processes=args.workers) as pool:
        for res in tqdm(pool.imap_unordered(process_one, tasks), total=len(tasks)):
            acc.append(res)

    idx_csv = out_root.parent / "index.csv" if out_root.name == "preprocessed" else out_root / "index.csv"
    idx_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(idx_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["apk_id", "label", "methods", "permissions", "cfg", "apk_path", "error"])
        w.writeheader()
        for r in acc:
            w.writerow({
                "apk_id": r.get("apk_id"),
                "label": r.get("label"),
                "methods": r.get("methods", ""),
                "permissions": r.get("permissions", ""),
                "cfg": r.get("cfg", ""),
                "apk_path": r.get("apk_path"),
                "error": r.get("error", ""),
            })
    print("Wrote index to", idx_csv)

if __name__ == "__main__":
    main()

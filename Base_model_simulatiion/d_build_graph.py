import torch
from torch_geometric.data import Data
import numpy as np
import os
from gensim.models import Word2Vec
from androguard.misc import AnalyzeDex  # Updated import

def get_methods(dex_path):
    try:
        # Updated way to read DEX files in newer Androguard versions
        _, _, dx = AnalyzeDex(dex_path)
        return [m.get_name() for m in dx.get_methods()]
    except Exception as e:
        print(f"Error processing {dex_path}: {str(e)}")
        return []

def build_graph(methods, word2vec_model, label, q=0.3, threshold=0.5):
    # Filter methods that exist in the vocabulary
    embeddings = [word2vec_model.wv[m] for m in methods if m in word2vec_model.wv]
    if not embeddings:
        return None

    # Build adjacency matrix
    adj = np.zeros((len(embeddings), len(embeddings)))
    for i in range(len(embeddings)):
        for j in range(len(embeddings)):
            sim = np.dot(embeddings[i], embeddings[j]) / (np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]))
            if sim > threshold:
                adj[i][j] = (1 - q) * sim + q * np.sum(adj[:, j])

    # Convert to PyG format
    edge_index = torch.tensor(np.where(adj > 0), dtype=torch.long)
    edge_attr = torch.tensor(adj[adj > 0], dtype=torch.float)
    x = torch.tensor(embeddings, dtype=torch.float)
    y = torch.tensor([1 if label == "malware" else 0], dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

def main():
    # Get paths relative to project structure
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    dex_dir = os.path.join(project_root, "dex")
    model_path = os.path.join(project_root, "word2vec.model")
    graphs_dir = os.path.join(project_root, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    # Load Word2Vec model
    try:
        model = Word2Vec.load(model_path)
        print(f"Successfully loaded Word2Vec model from {model_path}")
    except Exception as e:
        print(f"Failed to load Word2Vec model: {str(e)}")
        return

    # Process all DEX files and build graphs
    graphs = []
    for label in ["malware", "benign"]:
        label_dex_dir = os.path.join(dex_dir, label)
        if not os.path.exists(label_dex_dir):
            print(f"Directory not found: {label_dex_dir}")
            continue

        dex_files = [f for f in os.listdir(label_dex_dir) if f.endswith('.dex')]
        print(f"Found {len(dex_files)} DEX files in {label}")

        for dex_file in dex_files:
            dex_path = os.path.join(label_dex_dir, dex_file)
            methods = get_methods(dex_path)

            if methods:
                graph = build_graph(methods, model, label)
                if graph is not None:
                    # Save each graph separately
                    graph_name = f"{label}_{os.path.splitext(dex_file)[0]}.pt"
                    torch.save(graph, os.path.join(graphs_dir, graph_name))
                    graphs.append(graph)
                    print(f"Created graph: {graph_name}")

    print(f"\nSuccessfully created {len(graphs)} graphs in {graphs_dir}")

if __name__ == "__main__":
    main()
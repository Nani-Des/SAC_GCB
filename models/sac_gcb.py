#!/usr/bin/env python
"""
Stages 3–4 — Dual-channel GNN and fusion head (compact).
- Semantic encoder: GAT (3 layers)
- Structural encoder: GraphSAGE (3 layers, residual + LayerNorm)
- Fusion: mean pool (G1) + max pool (G2) + cross-attention (Q=G1, K,V=G2) -> MLP

Use with `train.py`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv, LayerNorm, global_mean_pool, global_max_pool

class GATEncoder(nn.Module):
    def __init__(self, in_dim, h=[256,128,64], heads=[8,4,1], dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        dims = [in_dim] + h
        for i in range(3):
            self.convs.append(GATConv(dims[i], h[i]//heads[i], heads=heads[i], dropout=dropout, add_self_loops=True))
            self.norms.append(LayerNorm(h[i]))
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = F.elu(x)
            x = norm(x, batch)
            x = F.dropout(x, p=self.dropout, training=self.training)
        pooled = global_mean_pool(x, batch)  # semantic: mean
        return x, pooled  # node, graph

class SAGEEncoder(nn.Module):
    def __init__(self, in_dim, h=[256,128,64], dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(in_dim, h[0]), SAGEConv(h[0], h[1]), SAGEConv(h[1], h[2])])
        self.norms = nn.ModuleList([LayerNorm(h[0]), LayerNorm(h[1]), LayerNorm(h[2])])
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        h = None
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x_in = x if h is None else h
            h = conv(x_in, edge_index)
            h = F.relu(h)
            h = norm(h, batch)
            if i > 0:
                # simple residual
                h = h + x_in[:h.size(0)] if x_in.size(-1) == h.size(-1) else h
            h = F.dropout(h, p=self.dropout, training=self.training)
        pooled = global_max_pool(h, batch)  # structural: max
        return h, pooled

class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model=64, d_out=128):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model*3, d_out)

    def forward(self, sem_graph_repr, str_nodes, str_batch):
        # sem_graph_repr: [B, d], use it as Q
        # For attention, we need per-batch segments from str_nodes
        # We'll compute context per graph in the batch.
        B = sem_graph_repr.size(0)
        d = sem_graph_repr.size(1)
        ctx_list = []
        Q = self.q_proj(sem_graph_repr)  # [B, d]
        K = self.k_proj(str_nodes)       # [N2, d]
        V = self.v_proj(str_nodes)       # [N2, d]
        for b in range(B):
            mask = (str_batch == b)
            k = K[mask]  # [n_b, d]
            v = V[mask]  # [n_b, d]
            q = Q[b:b+1] # [1, d]
            if k.size(0) == 0:
                ctx = torch.zeros_like(q)
            else:
                att = torch.softmax((q @ k.T) / (d ** 0.5), dim=-1)  # [1, n_b]
                ctx = att @ v  # [1, d]
            ctx_list.append(ctx)
        C = torch.cat(ctx_list, dim=0)  # [B, d]
        fused = torch.cat([sem_graph_repr, C], dim=1)  # [B, 2d]
        # Also include a summary of structural graph via mean of V per graph
        str_summary = []
        for b in range(B):
            mask = (str_batch == b)
            if mask.sum() == 0:
                str_summary.append(torch.zeros((1, d), device=sem_graph_repr.device))
            else:
                str_summary.append(V[mask].mean(dim=0, keepdim=True))
        S = torch.cat(str_summary, dim=0)
        fused = torch.cat([fused, S], dim=1)  # [B, 3d]
        return self.out(fused)  # [B, d_out]

class SACGCB(nn.Module):
    def __init__(self, g1_in_dim, g2_in_dim, hidden=[256,128,64], heads=[8,4,1], dropout=0.3, num_classes=2):
        super().__init__()
        self.gat = GATEncoder(g1_in_dim, h=hidden, heads=heads, dropout=dropout)
        self.sage = SAGEEncoder(g2_in_dim, h=hidden, dropout=dropout)
        self.fusion = CrossAttentionFusion(d_model=hidden[-1], d_out=128)
        self.mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, g1, g2):
        # g1, g2 are PyG Batch objects
        g1_nodes, g1_graph = self.gat(g1.x, g1.edge_index, g1.batch)
        g2_nodes, g2_graph = self.sage(g2.x, g2.edge_index, g2.batch)
        fused = self.fusion(g1_graph, g2_nodes, g2.batch)
        logits = self.mlp(fused)
        return logits

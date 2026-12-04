"""Neural models for multi-class DDI type prediction (86 classes).

LinearDDI   - multinomial logistic regression on concatenated fingerprints (baseline)
DeepDDI     - MLP on concatenated fingerprints (after Ryu et al., PNAS 2018)
GINDDI      - Graph Isomorphism Network molecular encoder (Xu et al., ICLR 2019)
SafeRxNet   - proposed: GIN graph encoder + fingerprint encoder with gated fusion,
              direction-aware pair head [h_a, h_b, h_a*h_b, h_a-h_b]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedGraphs:
    """All drug graphs packed into one disjoint graph (encoded once per step)."""

    def __init__(self, graphs):
        xs, eis, batch, off = [], [], [], 0
        for i, g in enumerate(graphs):
            xs.append(g["x"])
            eis.append(g["edge_index"] + off)
            batch.append(torch.full((g["x"].shape[0],), i, dtype=torch.long))
            off += g["x"].shape[0]
        self.x = torch.cat(xs)
        self.edge_index = torch.cat(eis, 1)
        self.batch = torch.cat(batch)
        self.n_graphs = len(graphs)


class GINLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, x, edge_index):
        agg = torch.zeros_like(x).index_add_(0, edge_index[1], x[edge_index[0]])
        return self.mlp((1 + self.eps) * x + agg)


class GINEncoder(nn.Module):
    def __init__(self, atom_dim, hidden=128, layers=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(atom_dim, hidden)
        self.layers = nn.ModuleList(GINLayer(hidden) for _ in range(layers))
        self.dropout = dropout
        self.out_dim = hidden * (layers + 1)  # jumping-knowledge concat

    def node_embeddings(self, x, edge_index):
        h = self.inp(x)
        hs = [h]
        for layer in self.layers:
            h = F.dropout(F.relu(layer(h, edge_index)), self.dropout, self.training) + h
            hs.append(h)
        return torch.cat(hs, 1)

    def forward(self, g: BatchedGraphs, x=None):
        node = self.node_embeddings(g.x if x is None else x, g.edge_index)
        summed = torch.zeros(g.n_graphs, node.shape[1]).index_add_(0, g.batch, node)
        counts = torch.bincount(g.batch, minlength=g.n_graphs).clamp(min=1).unsqueeze(1)
        return summed / counts


def pair_head(in_dim, n_classes, hidden=512, dropout=0.3):
    return nn.Sequential(nn.Linear(4 * in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden // 2, n_classes))


def combine(ha, hb):
    return torch.cat([ha, hb, ha * hb, ha - hb], 1)


class LinearDDI(nn.Module):
    uses_graph = False

    def __init__(self, feat_dim, n_classes, **_):
        super().__init__()
        self.fc = nn.Linear(2 * feat_dim, n_classes)

    def forward(self, feats, a, b, graphs=None):
        return self.fc(torch.cat([feats[a], feats[b]], 1))


class DeepDDI(nn.Module):
    uses_graph = False

    def __init__(self, feat_dim, n_classes, hidden=1024, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * feat_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden // 2, n_classes))

    def forward(self, feats, a, b, graphs=None):
        return self.net(torch.cat([feats[a], feats[b]], 1))


class GINDDI(nn.Module):
    uses_graph = True

    def __init__(self, feat_dim, n_classes, atom_dim, **_):
        super().__init__()
        self.enc = GINEncoder(atom_dim)
        self.head = pair_head(self.enc.out_dim, n_classes)

    def drug_embeddings(self, feats, graphs, x=None):
        return self.enc(graphs, x)

    def forward(self, feats, a, b, graphs=None, x=None):
        h = self.drug_embeddings(feats, graphs, x)
        return self.head(combine(h[a], h[b]))


class SafeRxNet(nn.Module):
    """Proposed hybrid: structural graph view + substructure fingerprint view,
    fused per drug with a learned sigmoid gate."""
    uses_graph = True

    def __init__(self, feat_dim, n_classes, atom_dim, dim=256, **_):
        super().__init__()
        self.enc = GINEncoder(atom_dim)
        self.g_proj = nn.Linear(self.enc.out_dim, dim)
        self.f_proj = nn.Sequential(nn.Linear(feat_dim, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, dim))
        self.gate = nn.Linear(2 * dim, dim)
        self.head = pair_head(dim, n_classes)

    def drug_embeddings(self, feats, graphs, x=None):
        hg = self.g_proj(self.enc(graphs, x))
        hf = self.f_proj(feats)
        z = torch.sigmoid(self.gate(torch.cat([hg, hf], 1)))
        return z * hg + (1 - z) * hf

    def forward(self, feats, a, b, graphs=None, x=None):
        h = self.drug_embeddings(feats, graphs, x)
        return self.head(combine(h[a], h[b]))


MODELS = {"logistic_regression": LinearDDI, "deepddi_mlp": DeepDDI, "gin": GINDDI, "saferx_net": SafeRxNet}

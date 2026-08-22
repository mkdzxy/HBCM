"""
Supervised GNN edge-classifier for connection-level coupling detection.

Architecture (recognizable, not exotic -- so it can't be waved away as a
weak baseline):
  * dense mean-aggregator GraphSAGE encoder over each subject's SC graph
    (N=40 is tiny, so dense message passing is exact and fast);
  * an MLP edge head that classifies each region pair (i,j) as coupled
    from the two node embeddings, their interaction, and the raw SC/FC of
    that pair plus a same-network flag.

The model is trained supervised on a subset of connection labels and
predicts held-out connections -- the label supervision HBCM never receives,
which is the point conceded honestly in the response letter.
"""

import numpy as np
import torch
import torch.nn as nn


def build_node_features(sc, fc, net, K):
    """Per-subject node features: network one-hot + SC/FC node summaries.

    sc, fc : [N, N]   net : [N] (1..K)
    returns [N, K+4]
    """
    N = sc.shape[0]
    onehot = np.zeros((N, K))
    onehot[np.arange(N), net - 1] = 1.0
    sc_strength = sc.sum(1, keepdims=True)
    sc_deg = (sc > 0).sum(1, keepdims=True).astype(float)
    fc_mean = fc.mean(1, keepdims=True)
    fc_absmean = np.abs(fc).mean(1, keepdims=True)
    feat = np.concatenate([onehot, sc_strength, sc_deg, fc_mean, fc_absmean], axis=1)
    return feat.astype(np.float32)


def normalized_adj(sc):
    """Row-normalized adjacency with self-loops for mean aggregation."""
    A = sc.copy().astype(np.float32)
    np.fill_diagonal(A, 0.0)
    A = A + np.eye(A.shape[0], dtype=np.float32)
    d = A.sum(1, keepdims=True)
    d[d == 0] = 1.0
    return A / d


class SAGEEncoder(nn.Module):
    def __init__(self, in_dim, hid=32, out=32, layers=2, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hid] * (layers - 1) + [out]
        self.self_w = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.neigh_w = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, X, Ahat):
        # X: [N, F]  Ahat: [N, N] row-normalized
        h = X
        for i, (sw, nw) in enumerate(zip(self.self_w, self.neigh_w)):
            agg = Ahat @ h
            h = sw(h) + nw(agg)
            if i < len(self.self_w) - 1:
                h = self.drop(self.act(h))
        return h  # [N, out]


class EdgeHead(nn.Module):
    def __init__(self, node_dim, extra=3, hid=32, dropout=0.1):
        super().__init__()
        in_dim = 3 * node_dim + extra   # h_i, h_j, h_i*h_j, [sc,fc,same_net]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hid, 1),
        )

    def forward(self, h, ii, jj, edge_extra):
        hi, hj = h[ii], h[jj]
        feats = torch.cat([hi, hj, hi * hj, edge_extra], dim=1)
        return self.net(feats).squeeze(1)   # logits


class GNNEdgeClassifier(nn.Module):
    def __init__(self, in_dim, edge_extra_dim=3, node_out=32, hid=32, layers=2, dropout=0.1):
        super().__init__()
        self.enc = SAGEEncoder(in_dim, hid=hid, out=node_out, layers=layers, dropout=dropout)
        self.head = EdgeHead(node_out, extra=edge_extra_dim, hid=hid, dropout=dropout)

    def forward(self, X, Ahat, ii, jj, edge_extra):
        h = self.enc(X, Ahat)
        return self.head(h, ii, jj, edge_extra)

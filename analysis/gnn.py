"""Supervised GraphSAGE comparison on fixed pairs of regions."""
import copy
import numpy as np
import torch
from torch import nn
from scipy.special import expit
from scipy.stats import rankdata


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


def predict(x, z, network, i, j, train, val, y_train, y_val, seed):
    torch.set_num_threads(1)
    net = network.astype(int)
    nodes = np.stack([build_node_features(sc, fc, net, 4) for sc, fc in zip(x, z)])
    adj = np.stack([normalized_adj(sc) for sc in x])
    same = (net[i] == net[j]).astype(np.float32)
    edges = np.stack([np.stack([sc[i, j], fc[i, j], same], axis=1)
                      for sc, fc in zip(x, z)]).astype(np.float32)
    # All nodes are observed. Edge scaling uses the training pairs alone.
    for data, ref in [(nodes, nodes.reshape(-1, 8)), (edges, edges[:, train].reshape(-1, 3))]:
        data[:] = (data - ref.mean(0)) / (ref.std(0) + 1e-6)
    subjects = list(zip(*map(torch.from_numpy, (nodes, adj, edges))))
    labels = torch.tensor(y_train, dtype=torch.float32)
    ii, jj, tr, va = map(torch.tensor, (i, j, train, val))
    torch.manual_seed(seed)
    model = GNNEdgeClassifier(in_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=.005, weight_decay=.0001)
    loss_fn = nn.BCEWithLogitsLoss()
    best, stale = -1, 0
    for _ in range(300):
        model.train()
        optimizer.zero_grad()
        loss = sum(loss_fn(model(X, A, ii[tr], jj[tr], E[tr]), y)
                   for (X, A, E), y in zip(subjects, labels)) / len(subjects)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            p = np.concatenate([model(X, A, ii[va], jj[va], E[va]).sigmoid().numpy()
                                for X, A, E in subjects])
        positive = y_val.ravel().astype(bool)
        n = positive.sum()
        score = (rankdata(p)[positive].sum() - n*(n+1)/2) / (n*(len(p)-n))
        if not np.isfinite(score):
            raise ValueError("Invalid validation AUC")
        if score > best + 1e-4:
            weights = copy.deepcopy(model.state_dict())
            best, stale = score, 0
        else:
            stale += 1
            if stale == 40:
                break
    model.load_state_dict(weights)
    with torch.no_grad():
        logits = np.stack([model(X, A, ii, jj, E).numpy() for X, A, E in subjects])
    return expit(np.clip(logits, -30, 30))

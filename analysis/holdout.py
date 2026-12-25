"""SC-specific evidence for the 112 participants outside the training sample."""
from functools import lru_cache
from pathlib import Path
import csv
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from scipy.special import expit, roots_hermitenorm

ROOT = Path("results/holdout")
quadrature = lru_cache(None)(roots_hermitenorm)


def probability(a, v):
    # Integrate out the unseen participant and any unseen connection.
    h, w = quadrature(max(128, 32 * int(np.ceil(v.max() / 5))))
    return expit(a[:, None] + np.sqrt(v[:, None]) * h) @ (w / np.sqrt(2 * np.pi))


def norm(x, v):
    return np.exp(-.5 * x*x/v) / np.sqrt(2 * np.pi*v)


def curve(u, ell, y, alpha, x):
    def kernel(r):
        v = np.sqrt(3)/ell * abs(r[:, None] - u)
        return (1+v) * np.exp(-v)
    return alpha + kernel(x) @ np.linalg.solve(kernel(u) + np.eye(len(u))*1.e-8, y)


def marginal(m, v, z):
    # Average over training SC. Approximate narrow bins of GP means by
    # their first two moments and interpolate the resulting log density.
    key = np.floor((m-m.min()) / (.04*np.sqrt(v))).astype(int)
    c = np.bincount(key)
    mu = np.bincount(key, m) / np.maximum(c, 1)
    var = v + np.bincount(key, (m-mu[key])**2) / np.maximum(c, 1)
    use = c > 0
    g = np.linspace(z.min(), z.max(), 401)
    q = norm(g[:, None]-mu[use], var[use]) @ (c[use]/len(m))
    return np.exp(CubicSpline(g, np.log(q))(z))


def rotate(key, rng):
    # Random cyclic shifts have no self-matches in groups of size >= 2.
    order = np.lexsort((rng.random(len(key)), key))
    _, n = np.unique(key, return_counts=True)
    assert n.min() >= 2
    to = np.arange(len(key)) + 1
    to[n.cumsum()-1] = n.cumsum()-n
    perm = np.empty_like(order)
    perm[order] = order[to]
    return perm


def exchanges(subject, distance, width, rng):
    # Restrict BOTH comparisons to observations with a distance-matched partner.
    bins = np.floor(distance / width).astype(int)
    key = subject * (bins.max()+1) + bins
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    keep = np.flatnonzero(n[inv] >= 2)
    if not len(keep):
        return keep, None, None
    swaps = [keep[rotate(k[keep], rng)] for k in (subject, key) for _ in range(3)]
    return keep, swaps, np.zeros((6, len(keep)))


def score(d, f, distance_rows=None):
    assert np.array_equal(f["ids"], d["ids"])
    ids = d["ids"].astype(int)-1
    test = d["mask"].astype(bool)
    train = test[:, ids].copy()
    test[:, ids] = False
    seen = train.any(1)
    index = seen.cumsum()-1
    e, s = np.where(test)
    assert len(e) == 3135125 and train.sum() == 672318
    group = d["group"].astype(int)-1
    order = np.argsort(group[e], kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(group[e]))[:-1])
    out = np.empty((4, len(e)), dtype=np.float32)
    widths = (1, 5) if distance_rows is not None else ()
    if widths:
        coords = d["coords"]
        j, i = np.tril_indices(len(coords), -1)  # MATLAB upper triangle
        dist = np.linalg.norm(coords[i]-coords[j], axis=1)
        assert dist.shape == group.shape and np.isfinite(dist).all()
        rng = {w: np.random.default_rng(34017) for w in widths}
        totals = {w: np.zeros((test.shape[1], 7)) for w in widths}
    for b, ix in enumerate(rows):
        edge, inv, counts = np.unique(e[ix], return_inverse=True, return_counts=True)
        common = seen[edge]
        x, z = d["x"][e[ix], s[ix]], d["z"][e[ix], s[ix]]
        # Rotate across eligible test participants at the same anatomical pair.
        perm = np.arange(len(x))+1
        perm[counts.cumsum()-1] = counts.cumsum()-counts
        assert np.array_equal(e[ix][perm], e[ix])
        controls = {w: exchanges(s[ix], dist[e[ix]], w, rng[w]) for w in widths}
        r = group == b
        tx = d["x"][r][:, ids][train[r]]
        grid = np.linspace(min(x.min(), tx.min()), max(x.max(), tx.max()), 601)
        A, B, C, H = np.zeros((4, len(z)))
        for t, row in enumerate(f["trace"]):
            v0, vz = row[:2]
            beta, gamma, alpha, v = row[2+b::len(rows)]
            wv = np.full(len(edge), vz)
            wv[~common] += f["ev"][b, t]
            a = np.full(len(edge), gamma)
            a[common] += f["eta"][index[edge[common]], t]
            p = probability(a, wv)[inv]
            fun = CubicSpline(grid, curve(f["knots"][:, b], f["ell"][b, t],
                                          f["uu"][:, b, t], alpha, grid))
            m = fun(x)
            A += p * norm(z-m, v)
            B += (1-p) * norm(z-beta, v0)
            C += p * marginal(fun(tx), v, z)
            H += p * norm(z-m[perm], v)
            for keep, swaps, density in controls.values():
                if len(keep):
                    for dest, src in zip(density, swaps):
                        dest += p[keep] * norm(z[keep]-m[src], v)
        for w, (keep, _, density) in controls.items():
            if len(keep):
                obs = s[ix][keep]
                log_diff = np.log(A[keep]+B[keep]) - np.log(density+B[keep])
                totals[w][:, 0] += np.bincount(obs, minlength=test.shape[1])
                for dest, diff in zip(totals[w][:, 1:].T, log_diff):
                    dest += np.bincount(obs, diff, minlength=test.shape[1])
        # Average densities across states before taking ratios.
        out[:, ix] = [A/(A+B), np.log(A/C), np.log((A+B)/(C+B)), np.log((H+B)/(C+B))]
    assert np.isfinite(out).all()
    for w in widths:
        valid = totals[w][:, 0] > 0
        assert valid.sum() == 112
        n = totals[w][valid, 0]
        # Average within participants, then over three shifts and 112 people.
        delta = (totals[w][valid, 1:] / n[:, None]).reshape(-1, 2, 3).mean(2)
        loose, matched = delta.mean(0)
        distance_rows.append(dict(seed=f["seed"], width_mm=w, observations=int(n.sum()),
                                  unrestricted=loose, matched=matched,
                                  reduction=1-matched/loose, positive_matched=int((delta[:, 1]>0).sum())))
    return s, out


def summarize(s, values):
    r, L, D, exchanged = values
    counts = np.bincount(s)
    use = counts > 0
    def participant_means(x):
        return np.bincount(s, weights=x)[use] / counts[use]
    own, other = map(participant_means, (D, exchanged))
    return dict(mean_r=r.mean(dtype=float), mean_D=D.mean(dtype=float),
                positive_D=np.sum(own > 0), participants=len(own),
                nonpositive_L_given_high_r=np.mean(L[r >= .90] <= 0),
                own_better=np.sum(own > other), retained_gain=other.mean()/own.mean())


def main():
    data = loadmat(ROOT / "pairs.mat", simplify_cells=True)
    rows, distance = [], []
    for seed in (94001, 94002):
        for free in (0, 1):
            fit = loadmat(ROOT / f"fit_{seed}_{free}.mat", simplify_cells=True)
            assert fit["seed"] == seed and fit["free"] == free
            row = dict(seed=seed, reference="estimated" if free else "zero",
                       **summarize(*score(data, fit, None if free else distance)))
            rows.append(row)
            print(seed, row["reference"], f"mean D={row['mean_D']:.6f}",
                  f"positive D: {row['positive_D']}/{row['participants']}", flush=True)
    for name, records in (("prediction", rows), ("distance", distance)):
        with (ROOT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()

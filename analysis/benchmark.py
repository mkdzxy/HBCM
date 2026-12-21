"""Score the two Table 1 chains and optionally train the three GNN replicates."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

ROOT = Path("results/benchmark")
# Generate the split once in NumPy pair order. The MATLAB files use column order.
I, J = np.triu_indices(40, 1)
ORDER = J * (J - 1) // 2 + I
PERM = np.random.default_rng(0).permutation(780)
TEST, VAL, TRAIN = (np.sort(a) for a in np.split(PERM, [234, 312]))


def auc(y, p):
    pos = y.ravel().astype(bool)
    n = pos.sum()
    return (rankdata(p.ravel())[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))


def hbcm_scores(folder, key, truth):
    seeds = (96101, 96102) if key == "no_signal" else (96001, 96002)
    row = {}
    for i, seed in enumerate(seeds, 1):
        fit = loadmat(folder / f"{key}_{seed}.mat")
        p = fit["rho"][ORDER].T
        if (fit["seed"].item() != seed or p.shape != truth.shape
                or not np.all((0 <= p) & (p <= 1))):
            raise ValueError(f"Invalid fit for {key}, seed {seed}")
        row[f"all_{i}"] = auc(truth, p)
        row[f"test_{i}"] = auc(truth[:, TEST], p[:, TEST])
        row[f"brier_{i}"] = np.mean((p[:, TEST] - truth[:, TEST]) ** 2)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gnn", action="store_true", help="also train the GNN")
    args = parser.parse_args()
    if args.gnn:
        from gnn import predict
    rows = []
    keys = [f"{form}_snr0{level}" for form in
            ("linear", "sigmoid", "quadratic", "sinusoidal", "mixed") for level in (3, 5, 8)]
    for key in keys + ["no_signal"]:
        a = loadmat(ROOT / f"{key}.mat")
        y = a["truth"][ORDER].T.astype(bool)
        row = dict(condition=key, **hbcm_scores(ROOT, key, y))
        if args.gnn:
            # Test labels stay out of both fitting and epoch selection.
            scores = []
            for seed in range(3):
                p = predict(a["x"], a["z"], a["network"].ravel(), I, J, TRAIN, VAL,
                            y[:, TRAIN], y[:, VAL], seed)
                scores.append(auc(y[:, TEST], p[:, TEST]))
            row.update(gnn_mean=np.mean(scores), gnn_sd=np.std(scores, ddof=1))
        rows.append(row)
        print(key, *(f"{k}={v:.6f}" for k, v in row.items() if k != "condition"), flush=True)
    name = "comparison.csv" if args.gnn else "hbcm.csv"
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for metric in ["test_1", "test_2"] + (["gnn_mean"] if args.gnn else []):
        print(metric, "median over 15 signal conditions", np.median([r[metric] for r in rows[:-1]]))


if __name__ == "__main__":
    main()

"""Two-chain checks for parameters retained by hbcm_fit. CSV to stdout."""
import argparse
import csv
import sys

import arviz as az
import h5py
import numpy as np
from scipy.stats import spearmanr


def metrics(x):
    if not np.isfinite(x).all() or np.any(np.ptp(x, axis=1) == 0):
        return None, None, None, "not_assessed"
    r = float(az.rhat(x, method="rank"))
    b = float(az.ess(x, method="bulk"))
    t = float(az.ess(x, method="tail"))
    if not np.isfinite([r, b, t]).all():
        return r, b, t, "undefined"
    return r, b, t, "flag" if r > 1.01 or min(b, t) < 400 else "no_flag"


def regional(a, b):
    # MATLAB stores region x measure x state. Windows overlap and chains stay separate.
    if not np.array_equal(a["network_ids"][:], b["network_ids"][:]):
        raise ValueError("Different ROI order")
    for f, seed in ((a, 97001), (b, 97002)):
        if f["seed"][()].item() != seed or "region_trace" not in f:
            raise ValueError("Expected hbcm_human outputs in seed order 97001, 97002")
        np.testing.assert_array_equal(f["iterations"][:].ravel(), np.arange(3005, 8001, 5))
    x = np.stack([f["region_trace"][:] for f in (a, b)])
    assert x.shape == (2, 1000, 4, 378) and np.isfinite(x).all()
    writer = csv.writer(sys.stdout)
    writer.writerow(["measure", "window", "states_per_chain", "cohort_Rhat", "bulk_ESS",
                     "tail_ESS", "regions_failing", "regions_total"])
    for name, start in (("full", 0), ("last_half", 500)):
        for k, label in enumerate(("N", "P", "C", "V4")):
            y = x[:, start:, k, :]
            r, bulk, tail, _ = metrics(y.mean(2))
            failures = sum(metrics(z)[3] != "no_flag" for z in y.transpose(2, 0, 1))
            writer.writerow([label, name, y.shape[1], r, bulk, tail, failures, y.shape[2]])


def compare(a, b):
    if a["seed"][()].item() == b["seed"][()].item():
        raise ValueError("Use distinct chain seeds")
    for key in ("labels", "edges", "network_ids", "iterations", "reporting_neighbors", "epsilon"):
        if not np.array_equal(a[key][()], b[key][()]):
            raise ValueError("Chains differ in " + key)
    # MATLAB v7.3 matrices are transposed in h5py.
    n, p = a["draws"].shape
    if (n, p) != b["draws"].shape or n < 40:
        raise ValueError("Need matching arrays with at least 40 retained draws per chain")
    labels = ["".join(map(chr, row)).strip() for row in a["labels"][()].T]
    if len(labels) != p:
        raise ValueError("Parameter layout mismatch")
    x, y = a["rho"][()], b["rho"][()]
    valid = np.isfinite(x)
    if not np.array_equal(valid, np.isfinite(y)):
        raise ValueError("Different allocation masks")
    print("Allocation Spearman correlation:", spearmanr(x[valid], y[valid]).statistic,
          file=sys.stderr)
    print("Median absolute allocation difference:", np.median(np.abs(x[valid] - y[valid])),
          file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(["parameter", "window", "rhat", "ess_bulk", "ess_tail", "status"])
    for i in range(0, p, 128):
        block = np.stack([f["draws"][:, i:i+128] for f in (a, b)])
        for j, draws in enumerate(block.transpose(2, 0, 1)):
            for name, start in (("full", 0), ("last_half", n // 2)):
                writer.writerow([labels[i+j], name, *metrics(draws[:, start:])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional", action="store_true", help="S9 regional and S12 V4 checks")
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    with h5py.File(args.first) as a, h5py.File(args.second) as b:
        (regional if args.regional else compare)(a, b)

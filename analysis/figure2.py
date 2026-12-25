"""Summarize Figure 2 fits or check the paper's Supplementary_Data.zip."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr

ROOT = Path("results/dynamics")


def panels(rows, fit):
    def values(panel, field=fit):
        return np.array([float(r[field]) for r in rows if r["panel"] == panel])
    gains = values("A", "G_panel_A")
    order = np.argsort(gains)
    g, a = gains[order], values("A")[order]
    d = values("D")
    assert len(g) == 17 and len(d) == 8 and np.all(np.diff(g) > 0)
    step = np.argmax(np.diff(a))
    return dict(A_Spearman_rho=spearmanr(g, a).statistic,
                A_linear_R_squared=np.corrcoef(g, a)[0, 1]**2,
                A_largest_step=np.diff(a)[step], A_from_G=g[step], A_to_G=g[step+1],
                BC_within_minus_between=values("B-C").item(),
                D_mean_frequency=d.mean(), D_CV_percent=100*d.std(ddof=1)/d.mean(),
                EF_strong_minus_weak=values("E-F").item())


def effect(a, b):
    pooled = ((a.size-1)*a.var(ddof=1) + (b.size-1)*b.var(ddof=1))/(a.size+b.size-2)
    return (a.mean()-b.mean()) / np.sqrt(pooled)


def decompose_step(rows, field, coverage):
    # Section S7: mean C = nonempty fraction times conditional mean C.
    q = np.asarray(coverage)
    m = np.array([float(r[field]) for r in rows[8:10]]) / q  # G = 1 and 1.025
    return dict(A_nonempty_term=(q[1]-q[0])*m.mean(),
                A_conditional_term=(m[1]-m[0])*q.mean())


def summarize(chain):
    # MATLAB upper-triangle order. Average over participants before comparing edges.
    j, i = np.tril_indices(50, -1)
    rows, extra, coverage = [], {}, []
    for k in range(1, 28):
        seed = 97000+10*k+chain if chain else 0
        key = f"fig{k:02d}"
        a = loadmat(ROOT / f"{key}_{seed or 'original'}.mat", simplify_cells=True)
        if chain and not np.array_equal(a.get("schedule"), [15000, 5000, 5, 150, int(k >= 8)]):
            raise ValueError(f"Unverified sampling schedule for {key}, seed {seed}")
        c, p = a["C"], a["rho"]
        assert a["k"] == k and a["seed"] == seed and c.shape == (50, 30)
        assert p.shape == (1225, 30) and np.isfinite(c).all() and np.all((p >= 0) & (p <= 1))
        if k <= 17:
            panel, value = "A", c.mean()
            if chain:
                coverage.append(1-a["empty"])
        elif k == 18:
            within = a["network"][i] == a["network"][j]
            pair = p.mean(1)
            x, y = pair[within], pair[~within]
            panel, value = "B-C", x.mean()-y.mean()
            extra.update(BC_d=effect(x, y))
        elif k <= 26:
            panel, value = "D", p.mean()
        else:
            weak, strong = np.split(c.mean(0), 2)
            panel, value = "E-F", strong.mean()-weak.mean()
            extra.update(EF_d=effect(strong, weak), EF_weak_SD=weak.std(ddof=1),
                         EF_in_sample_fraction=np.mean(a["cluster"] == np.repeat([1, 2], 15)))
        rows.append(dict(configuration=key, panel=panel, G_panel_A=.775+.025*k if k <= 17 else "",
                         b_w=a["scales"][0], b_s=a["scales"][1], value=value))
    stats = panels(rows, "value")
    if chain:
        extra.update(decompose_step(rows, "value", coverage[8:10]))
    return rows, {**stats, **extra}


def check_supplement(path):
    with zipfile.ZipFile(path) as z:
        def read(name):
            filename = f"Figure2_{name}.csv"
            if filename not in z.namelist():
                raise ValueError(f"Missing {filename} in the supplementary data.")
            with z.open(filename) as f:
                return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))

        rows = read("Configurations")
        summary = read("Panels")
        connections = read("Connections")
        people = read("Participants")
        profiles = read("Profiles")

    reference = {int(r["chain"]): r for r in summary}
    if len(summary) != 2 or set(reference) != {1, 2}:
        raise ValueError("Expected panel summaries for chains 1 and 2.")
    if [r["configuration"] for r in rows] != [f"fig{k:02d}" for k in range(1, 28)]:
        raise ValueError("Expected configurations fig01 to fig27 in plotting order.")
    if [r["panel"] for r in rows] != ["A"] * 17 + ["B-C"] + ["D"] * 8 + ["E-F"]:
        raise ValueError("Unexpected panel assignments.")
    if (len(connections), len(people), len(profiles)) != (1225, 30, 60):
        raise ValueError("Expected 1,225 connections, 30 participants and 60 regional profiles.")
    if len({r["subject_id"] for r in people}) != 30:
        raise ValueError("Duplicate participant IDs.")
    np.testing.assert_allclose([float(r["G_panel_A"]) for r in rows[:17]], np.linspace(.8, 1.2, 17))
    for i in (1, 2):
        np.testing.assert_array_equal([int(r[f"seed{i}"]) for r in rows], 97000 + 10*np.arange(1, 28) + i)
        key = f"chain{i}"
        print(key)
        stats = panels(rows, key)
        within, between = [
            np.array([float(r[key]) for r in connections if r["connection_type"] == group])
            for group in ("within", "between")
        ]
        if (within.size, between.size) != (288, 937):
            raise ValueError("Unexpected within- or between-network connection count.")
        stats["BC_d"] = effect(within, between)
        np.testing.assert_allclose(within.mean() - between.mean(), stats["BC_within_minus_between"])

        by_id = {r["subject_id"]: r for r in profiles if int(r["chain"]) == i}
        if set(by_id) != {r["subject_id"] for r in people}:
            raise ValueError(f"Participant IDs do not match the profiles for {key}.")
        means = np.array([np.mean([float(by_id[r["subject_id"]][f"C_{j}"]) for j in range(1, 51)])
                          for r in people])
        np.testing.assert_allclose(means, [float(r[key + "_C"]) for r in people])
        groups = np.array([int(r["true_group"]) for r in people])
        np.testing.assert_array_equal(np.sort(groups), np.repeat([1, 2], 15))
        weak = groups == 1
        stats["EF_d"] = effect(means[~weak], means[weak])
        stats["EF_weak_SD"] = means[weak].std(ddof=1)
        clusters = np.array([int(r[key + "_cluster"]) for r in people])
        stats["EF_in_sample_fraction"] = np.mean(clusters == groups)
        np.testing.assert_allclose(means[~weak].mean() - means[weak].mean(), stats["EF_strong_minus_weak"])

        stats.update(decompose_step(rows, key, [float(r[key + "_nonempty"]) for r in rows[8:10]]))
        if set(stats) != set(reference[i]) - {"chain"}:
            raise ValueError("Panel summary fields do not match the Figure 2 statistics.")
        for label, value in stats.items():
            np.testing.assert_allclose(value, float(reference[i][label]), atol=1e-8)
            print(f"  {label} = {value:.7g}")


def check_inputs():
    # Hash the arrays, not the MAT headers. Numerical libraries may differ.
    from benchmark import ORDER, TEST
    manifest = Path(__file__).resolve().parents[1] / "dynamics" / "inputs.sha256"
    checked = 0
    mismatches = []
    for line in manifest.read_text().splitlines():
        key, expected = line.split()
        path = ROOT / ("ou.mat" if key == "ou" else f"input{key}.mat")
        if not path.exists():
            continue
        data = loadmat(path, simplify_cells=True)
        arrays = [data["x"], data["z"], data["network"]]
        if key == "ou":
            arrays.extend([data["truth"], np.isin(np.arange(780), ORDER[TEST])])
        digest = hashlib.sha256()
        for value in arrays:
            digest.update(np.ascontiguousarray(value, dtype="<f8").tobytes())
        checked += 1
        if digest.hexdigest() != expected:
            mismatches.append(key)
    if not checked:
        raise SystemExit("No generated inputs found in results/dynamics.")
    print(f"Exact matches: {checked-len(mismatches)}/{checked} available datasets (21 total)")
    if mismatches:
        raise SystemExit("Input differences in " + ", ".join(mismatches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("supplement", nargs="?", help="Supplementary_Data.zip")
    source.add_argument("--fits", choices=["original", "revised"],
                        help="revised: both Figure 2 chains, original: legacy comparison only")
    source.add_argument("--check-inputs", action="store_true", help="compare available inputs to the study")
    args = parser.parse_args()
    if args.check_inputs:
        return check_inputs()
    if args.supplement:
        return check_supplement(args.supplement)
    for chain in ([0] if args.fits == "original" else [1, 2]):
        rows, stats = summarize(chain)
        key = f"chain{chain}" if chain else "original"
        with (ROOT / f"figure2_{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(key)
        for name, value in stats.items():
            print(f"  {name} = {value:.8g}")


if __name__ == "__main__":
    main()

"""Summarize one hbcm_human chain at a time (Sections S12, S14 and S15)."""
import csv
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import rankdata


def write(folder, name, header, rows):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def rho(x, y):
    # Vectorized Spearman correlations along the last axis, averaging tied ranks.
    def centered(a):
        r = rankdata(a, axis=-1)
        return r - r.mean(-1, keepdims=True)
    a, b = centered(x), centered(y)
    return (a*b).sum(-1) / np.sqrt((a*a).sum(-1) * (b*b).sum(-1))


def summarize(folder):
    # MATLAB v7.3 reverses dimensions. Maps below are participant x region.
    with h5py.File(folder / "chain.mat") as f:
        if "Cmaps" not in f:
            raise ValueError("Need the draw-level summaries from hbcm_human.")
        lab = f["network_ids"][:].ravel()
        maps, xyz = f["Cmaps"][:], f["coords"][:]
        scales, fixed = f["standardized_fc"][:], f["fixed_maps"][:]
        profile, P = f["profile"][:], f["Pis"][:]
        selected, paired = f["selected_profile"][:], f["paired_count"][:]
        magnitude = f["weighted_fc"][0]
        residual = f["residual_share"][:].ravel()
        counts, eligible = f["neighbors"][:], f["eligible"][:]
        np.testing.assert_allclose(maps[0, 0].mean(0), f["region_trace"][:, 2].mean(0))
    assert maps.shape == (2, 6, 136, 378) and np.isfinite(maps).all()
    assert np.all(paired > 0) and np.isfinite(profile).all()
    ids = np.unique(lab)

    def network(x):
        return np.stack([np.median(x[..., lab == k], axis=-1) for k in ids], axis=-1)

    contrasts, ranks, anatomy = [], [], []
    for win, x, mag, n in zip(("full", "last_half"), maps, scales, counts):
        region = x.mean(1)
        net = network(region)
        pos = rankdata(-net, axis=1)
        individual = rankdata(-network(x), axis=-1)
        ranks.extend((win, int(k), *v) for k, v in zip(ids, pos.T))
        for k, y in enumerate(region):
            gate = k if k in (1, 2) else 0
            used = eligible[gate] if k in (3, 5) else n[gate]
            anatomy.append((win, f"V{k}", *rho(y, [abs(xyz[0]), xyz[1], xyz[2], mag]),
                            used.min(), used.max(), eligible[gate].min(), eligible[gate].max()))
        for i, j in [(0, 1), (0, 2), (0, 3), (0, 4), (3, 5), (4, 5)]:
            people = rho(x[i], x[j])
            shift = abs(individual[i]-individual[j]).max(1)
            mae = abs(region[i]-region[j]).mean() if (i < 4) == (j < 4) else ""
            contrasts.append((win, f"V{i}", f"V{j}", rho(region[i], region[j]),
                              rho(net[i], net[j]), abs(pos[i]-pos[j]).max(), mae,
                              np.median(people), people.min(), (people < 0).sum(),
                              np.median(shift), shift.max(), (shift >= 5).sum()))
    write(folder, "definitions", "window from to region_r network_r max_shift MAE "
          "median_person_r min_person_r negative_people median_shift largest_shift people_shift_ge5", contrasts)
    write(folder, "network_ranks", "window network V0 V1 V2 V3 V4 V5", ranks)
    write(folder, "associations", "window variant midline anterior superior standardized_FC "
          "min_used max_used min_eligible max_eligible", anatomy)

    C = maps[0, 0]
    write(folder, "regional_checks", "region profile_SFC excess trim10 trim25",
          zip(range(1, len(lab)+1), profile.mean(0), *fixed))
    rows = []
    for name, a, b in [("P", P, profile), ("C", C, profile),
                       ("C_selected", selected[1], selected[0])]:
        u, v = a.mean(0), b.mean(0)
        rows.append((name, rho(u, v), rho(network(u), network(v)),
                     np.median(rho(a, b)), np.median(rho(a.T, b.T))))
    write(folder, "profile", "measure regions networks within_person within_region", rows)
    u, v = C.mean(0), profile.mean(0)
    a, b = rho(u, magnitude), rho(v, magnitude)
    partial = (rho(u, v)-a*b)/np.sqrt((1-a*a)*(1-b*b))
    print(folder, "C vs weighted |FC|", a, "partial r", partial,
          "median residual share", np.median(residual), "paired states", int(paired.sum()))


if __name__ == "__main__":
    for seed in (97001, 97002):
        summarize(Path("results") / str(seed))

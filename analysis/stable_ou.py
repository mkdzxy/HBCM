"""Generate the stable linear OU benchmark or score its two revised HBCM fits."""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat, savemat
from benchmark import I, J, ORDER, TEST, auc

ROOT = Path("results/dynamics")


def template():
    # Match MATLAB rng(1,'twister') uniform draws and its column-major label order.
    rng = np.random.RandomState(1)
    network = np.repeat(np.arange(1, 5), 10)
    sc = np.zeros((40, 40), order="F")  # preserve MATLAB row-sum order
    for i, j in zip(I, J):
        if rng.rand() < (.6 if network[i] == network[j] else .1):
            sc[i, j] = sc[j, i] = rng.rand()
    truth = rng.rand(780) < .5
    return sc, network, truth


def simulate():
    sc, network, truth = template()
    # Each participant has a perturbed drift matrix. HBCM sees the shared SC.
    strength = sc.sum(1)
    strength[strength == 0] = 1
    rng = np.random.default_rng(2601)
    cs = (sc / strength[:, None])[None] * (1 + .05*rng.standard_normal((30, 40, 40)))
    cs = (cs + cs.transpose(0, 2, 1))/2
    cs[:, np.arange(40), np.arange(40)] = 0
    drift = -1 + .8*np.linalg.eigvalsh(cs)
    dt = .01
    assert drift.max() < 0 and np.abs(1 + dt*drift).max() < 1
    state = np.zeros((30, 40))
    samples = []
    for t in range(20000):
        noise = rng.standard_normal(state.shape)
        state += dt*(-state + .8*np.einsum("sij,sj->si", cs, state)) + .5*np.sqrt(dt)*noise
        if t >= 2000 and (t-2000) % 50 == 0:
            samples.append(state.copy())
    samples = np.stack(samples)
    # Only positively labelled pairs retain dynamical FC.
    noise = .15*rng.standard_normal((30, 780))
    z = np.zeros((30, 40, 40))
    keep = truth[ORDER]
    for s in range(30):
        fc = np.corrcoef(samples[:, s, :], rowvar=False)[I, J]
        assert np.all(abs(fc[keep]) < .999)
        values = np.arctanh(np.clip(fc, -.999, .999))
        values[~keep] = noise[s, ~keep]
        z[s, I, J] = z[s, J, I] = values
    print(f"Maximum drift eigenvalue {drift.max():.6f}")
    return dict(z=z, x=np.tile(sc, (30, 1, 1)), network=network.astype(float)[:, None],
                truth=truth[:, None])


def score(a, seeds):
    y = a["truth"].ravel()[ORDER][TEST].astype(bool)
    mean_fc = a["z"][:, I[TEST], J[TEST]].mean(0)
    print(f"Mean FC pair AUC {auc(y, mean_fc):.8f}")
    for seed in seeds:
        fit = loadmat(ROOT / f"ou_{seed}.mat")
        p = fit["rho"][ORDER].T[:, TEST]
        if fit["seed"].item() != seed or p.shape != (30, 234) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Invalid OU fit")
        print(f"HBCM {seed} test AUC {auc(np.tile(y, 30), p):.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", nargs="?", const="revised", choices=["original", "revised"],
                        help="score completed fits (default: revised)")
    path = ROOT / "ou.mat"
    mode = parser.parse_args().score
    if mode:
        score(loadmat(path), (7401, 7402) if mode == "original" else (96301, 96302))
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        data = simulate()
        if path.exists():
            old = loadmat(path)
            if any(not np.array_equal(old[k], v) for k, v in data.items()):
                raise ValueError("Existing OU input differs. Use a fresh output directory.")
        else:
            savemat(path, data)

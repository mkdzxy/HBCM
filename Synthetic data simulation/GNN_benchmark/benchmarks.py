"""
Benchmark data for the GNN-vs-HBCM comparison (Reviewer R1.2 / R2.3).

Two independent data sources, matching the two MATLAB generators:

  1. generate_nonlinear_benchmark(...)  -- faithful Python port of
     generate_nonlinear_benchmark.m: a tanh-SDE dynamical model.
     MISSPECIFIED relative to HBCM (nobody's home turf) -> the fair fight,
     and the headline testbed for R1.2. Shared ground truth [N,N].

  2. load_mat_benchmark(path)  -- loads either MATLAB generator's output
     from a .mat file into the common representation below. This is the
     path used for the PRODUCTION run, so the GNN sees exactly the same
     data the other methods saw (and, for the well-specified benchmark
     from SubjectSpecificDataGenerator.m, its per-subject w_true).

Common representation returned by every loader (a Benchmark):
    sc   : [S, N, N] float   structural connectivity (HBCM/GNN input x_data)
    fc   : [S, N, N] float   Fisher-z functional connectivity (input z_data)
    net  : [N]       int      network label per region (1..K)
    gt   : [S, N, N] bool     per-connection coupling ground truth
                              (shared GT is broadcast across subjects)
    name : str

Numerical note: MATLAB's Mersenne-Twister stream is not reproduced by
numpy, so the port matches the *algorithm* and the *distribution*, not
seed-for-seed values. Statistics (coupled/uncoupled corr, coupled frac)
match the MATLAB diagnostics. For the production table the author should
export the real MATLAB-generated data and load it via load_mat_benchmark.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Benchmark:
    sc: np.ndarray      # [S, N, N]
    fc: np.ndarray      # [S, N, N]
    net: np.ndarray     # [N]
    gt: np.ndarray      # [S, N, N] bool
    name: str

    @property
    def S(self):
        return self.sc.shape[0]

    @property
    def N(self):
        return self.sc.shape[1]

    @property
    def K(self):
        return int(self.net.max())


def generate_nonlinear_benchmark(
    N=40, K=4, S=30, rho=0.5, G=1.2, sigma=0.5, tau=1.0, dt=0.01, T=200,
    transient=2000, sub_step=50, nonlinear=True, sc_var=0.05, noise_z=0.15,
    seed=1, verbose=True,
):
    """Faithful port of generate_nonlinear_benchmark.m."""
    rng = np.random.default_rng(seed)
    if N % K != 0:
        raise ValueError("N must be divisible by K.")

    phi = np.tanh if nonlinear else (lambda v: v)

    # network assignment: K equal consecutive blocks (1..K)
    netid = np.repeat(np.arange(1, K + 1), N // K)          # [N]

    # template SC: dense within-network, sparse between
    C = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            pedge = 0.6 if netid[i] == netid[j] else 0.1
            if rng.random() < pedge:
                w = rng.random()
                C[i, j] = w
                C[j, i] = w
    rs = C.sum(axis=1)
    rs[rs == 0] = 1.0
    Crn = C / rs[:, None]

    # fixed coupled/uncoupled labels on the upper triangle
    iu = np.triu_indices(N, k=1)
    n_edges = iu[0].size
    coupled_vec = rng.random(n_edges) < rho
    GT = np.zeros((N, N), dtype=bool)
    GT[iu] = coupled_vec
    GT = GT | GT.T

    nsteps = round(T / dt)
    sq = np.sqrt(dt)

    z_data = np.zeros((S, N, N))
    x_data = np.zeros((S, N, N))
    cc_all, cu_all = [], []

    for s in range(S):
        # subject-specific SC perturbation (symmetric, zero diagonal)
        Cs = Crn * (1 + sc_var * rng.standard_normal((N, N)))
        Cs = (Cs + Cs.T) / 2
        np.fill_diagonal(Cs, 0.0)

        # integrate the SDE (Euler-Maruyama)
        x = np.zeros(N)
        rec = np.zeros((nsteps, N))
        for t in range(nsteps):
            x = x + dt * (-x / tau + G * (Cs @ phi(x))) + sigma * sq * rng.standard_normal(N)
            rec[t, :] = x

        # FC = Fisher-z correlation of the downsampled post-transient series
        keep = rec[transient::sub_step, :]
        FC = np.corrcoef(keep, rowvar=False)
        np.fill_diagonal(FC, 0.0)
        FCz = np.arctanh(np.clip(FC, -0.999, 0.999))

        # observed FC: coupled -> dynamical FC; uncoupled -> null noise
        zc = FCz[iu]
        zu = noise_z * rng.standard_normal(n_edges)
        vals = zc.copy()
        vals[~coupled_vec] = zu[~coupled_vec]
        zmat = np.zeros((N, N))
        zmat[iu] = vals
        zmat = zmat + zmat.T

        z_data[s] = zmat
        x_data[s] = C                    # observed SC = raw template (per C5)

        scv = C[iu]
        if coupled_vec.sum() > 1:
            cc_all.append(np.corrcoef(scv[coupled_vec], zc[coupled_vec])[0, 1])
        if (~coupled_vec).sum() > 1:
            cu_all.append(np.corrcoef(scv[~coupled_vec], zu[~coupled_vec])[0, 1])

    gt3 = np.broadcast_to(GT, (S, N, N)).copy()
    b = Benchmark(sc=x_data, fc=z_data, net=netid, gt=gt3,
                  name=("nonlinear_tanh" if nonlinear else "linear_OU"))
    if verbose:
        print(f"[benchmark] {'NONLINEAR tanh' if nonlinear else 'LINEAR (Eq.5)'} "
              f"model | N={N} K={K} S={S} | coupled {100*coupled_vec.mean():.0f}% | "
              f"corr(SC,FC): coupled {np.mean(cc_all):+.3f}, "
              f"uncoupled {np.mean(cu_all):+.3f}")
    return b


def generate_wellspecified_stand_in(
    N=40, K=4, S=30, snr=0.5, rel_type="linear", subj_var=0.15, seed=1, verbose=True,
):
    """STAND-IN for SubjectSpecificDataGenerator.m -- for in-session preview
    of the per-subject regime and the SNR sweep ONLY.

    Captures the essential structure of the well-specified ('home turf')
    benchmark: per-subject coupling drawn from within/between-network
    probabilities, coupled FC = f(SC) + noise with SNR-controlled noise
    variance, uncoupled FC = noise. NOT byte-equivalent to the MATLAB
    generator; for the paper the author exports the real MATLAB output and
    loads it with load_mat_benchmark. Ground truth is PER-SUBJECT.
    """
    rng = np.random.default_rng(seed)
    netid = np.repeat(np.arange(1, K + 1), N // K)
    iu = np.triu_indices(N, k=1)
    same_net = netid[iu[0]] == netid[iu[1]]

    # structural connectivity: network structure, not log-transformed (per C5)
    base = np.where(same_net, 0.6 + 0.3 * rng.random(iu[0].size),
                    0.2 + 0.2 * rng.random(iu[0].size))
    SC = np.zeros((N, N)); SC[iu] = base; SC = SC + SC.T

    # per-subject coupling: ~62% within-network, ~38% between (manuscript)
    p_edge = np.where(same_net, 0.62, 0.38)
    forms = {
        "linear": lambda x: 0.8 * x,
        "sigmoid": lambda x: 0.6 / (1 + np.exp(-3 * (x - 0.6))) + 0.1,
        "quadratic": lambda x: 0.3 + 0.4 * x + 0.05 * x ** 2,
        "sinusoidal": lambda x: 0.2 * np.sin(1.5 * x) + 0.2,
        "random": lambda x: np.zeros_like(x),   # negative control
    }
    f = forms.get(rel_type, forms["linear"])

    x_e = base
    signal = f(x_e)
    sig_var = max(np.var(signal[p_edge > 0]), 1e-3)
    noise_var = sig_var * (1 / snr - 1) if 0 < snr < 1 else sig_var * 0.1

    z_data = np.zeros((S, N, N)); x_data = np.zeros((S, N, N)); w_true = np.zeros((S, N, N), bool)
    for s in range(S):
        ps = np.clip(p_edge + subj_var * rng.standard_normal(iu[0].size), 0.02, 0.98)
        w = rng.random(iu[0].size) < ps
        z = np.where(w, signal, 0.0) + np.sqrt(noise_var) * rng.standard_normal(iu[0].size)
        if rel_type == "random":
            z = np.sqrt(noise_var + sig_var) * rng.standard_normal(iu[0].size)
            w = rng.random(iu[0].size) < p_edge   # labels exist but carry no signal
        Z = np.zeros((N, N)); Z[iu] = z; Z = Z + Z.T
        W = np.zeros((N, N), bool); W[iu] = w; W = W | W.T
        z_data[s] = Z; x_data[s] = SC; w_true[s] = W

    b = Benchmark(sc=x_data, fc=z_data, net=netid, gt=w_true,
                  name=f"wellspec_standin_{rel_type}_snr{snr}")
    if verbose:
        cr = np.mean([w_true[s][iu].mean() for s in range(S)])
        print(f"[stand-in] well-specified {rel_type} | SNR={snr} | coupled {100*cr:.0f}% "
              f"(per-subject GT)")
    return b


def _load_v73(path):
    """Load a MATLAB v7.3 (HDF5) .mat into a dict of numpy arrays, undoing
    HDF5's Fortran-order axis reversal so shapes match the v7 reader
    (e.g. [S,N,N] rather than [N,N,S])."""
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        for k in f.keys():
            if k.startswith("#"):
                continue
            arr = np.array(f[k])
            if arr.ndim >= 2:
                arr = arr.transpose(tuple(reversed(range(arr.ndim))))
            out[k] = arr
    return out


def load_mat_benchmark(path, name=None):
    """Load a MATLAB benchmark .mat into the common Benchmark representation.

    Handles both generators:
      - generate_nonlinear_benchmark.m: struct B with z_data[S,N,N],
        x_data[S,N,N], network_assignment[N], ground_truth[N,N] (shared).
      - SubjectSpecificDataGenerator.generate: variables z_data[S,N,N],
        x_data[S,N,N], w_true[N,N,S] (per-subject), network_assign[N].
    """
    from scipy.io import loadmat
    try:
        import h5py
        is_h5 = h5py.is_hdf5(path)
    except Exception:
        is_h5 = False
    if is_h5:                         # MATLAB v7.3 files are HDF5
        m = _load_v73(path)
    else:
        m = loadmat(path, squeeze_me=True, struct_as_record=False)

    def find(*keys):
        for k in keys:
            if k in m:
                return m[k]
        # search one level into a struct named 'B' or 'benchmark'
        for holder in ('B', 'benchmark', 'data'):
            if holder in m:
                st = m[holder]
                for k in keys:
                    if hasattr(st, k):
                        return getattr(st, k)
        raise KeyError(f"none of {keys} found in {path}")

    z = np.asarray(find('z_data', 'z'))
    x = np.asarray(find('x_data', 'x', 'sc'))
    net = np.asarray(find('network_assignment', 'network_assign', 'net')).astype(int).ravel()

    # ground truth: either shared [N,N] or per-subject w_true [N,N,S]/[S,N,N]
    gt_raw = None
    for k in ('ground_truth', 'w_true', 'GT', 'gt'):
        try:
            gt_raw = np.asarray(find(k))
            break
        except KeyError:
            continue
    if gt_raw is None:
        raise KeyError("no ground_truth / w_true found")

    S, N = z.shape[0], z.shape[1]
    if gt_raw.ndim == 2:                         # shared [N,N] -> broadcast
        gt = np.broadcast_to(gt_raw.astype(bool), (S, N, N)).copy()
    elif gt_raw.shape == (N, N, S):              # per-subject [N,N,S] -> [S,N,N]
        gt = np.transpose(gt_raw, (2, 0, 1)).astype(bool)
    elif gt_raw.shape == (S, N, N):
        gt = gt_raw.astype(bool)
    else:
        raise ValueError(f"unexpected ground-truth shape {gt_raw.shape}")

    return Benchmark(sc=x.astype(float), fc=z.astype(float), net=net, gt=gt,
                     name=name or "mat_benchmark")


if __name__ == "__main__":
    b = generate_nonlinear_benchmark(seed=1)
    print("shapes:", b.sc.shape, b.fc.shape, b.net.shape, b.gt.shape,
          "| K =", b.K, "| coupled frac =", b.gt[0][np.triu_indices(b.N, 1)].mean().round(3))
    bl = generate_nonlinear_benchmark(seed=1, nonlinear=False)
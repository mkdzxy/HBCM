# Diagnostics

These scripts are not part of the analysis pipeline. Each one produces a
specific claim made in the manuscript, the Supplement, or the response to
reviewers. They are retained so those claims can be independently checked.

None of them needs to be run to reproduce the reported results — see
`RUN_ORDER.md` for that. All read the existing posterior chains.

---

## `run_convergence_diagnostics.m`

**Supports:** the convergence argument (Supplement; response to reviewers).

The likelihood has flat directions, so R-hat computed on raw parameter
components measures non-identifiability rather than sampling failure. Three
families of flat direction exist: one global (a constant moved between all
`gamma_kl` and all `zeta_s`), 153 per-pair between `gamma_kl` and the `eta_ij`
of that pair, and 153 per-pair between `alpha_kl` and the GP level `f_kl`. Only
the sums are identified.

This script reconstructs the identified combinations and reports R-hat and ESS
on those, alongside a direct chain-to-chain agreement block on the quantities
the paper actually reports.

Key outputs:

| quantity | raw R-hat | identified R-hat |
|---|---|---|
| `zeta_s` | 2.411 | 1.009 |
| `gamma_kl` | 2.180 | 1.177 |
| `alpha_kl` | 6.277 | 2.748 |

Chain-to-chain agreement on reported quantities: coupling probability map
r = 0.99998, regional coupling strength r = 0.99965, network density matrix
r = 1.00000.

The R-hat and ESS estimators were validated against analytic cases before use
(iid → R-hat 1.00; AR(1) with ρ = 0.9 → ESS 97 against a theoretical 105;
deliberately non-converged → R-hat 1.97). The ESS estimator is mildly
conservative.

**Caveat, stated in the paper:** the `alpha` correction is approximate — it uses
the mean GP value at the inducing points as a proxy for the GP's mean level over
the data. The residual 2.748 may partly reflect the diagnostic rather than the
model.

---

## `run_pair_convergence_diagnostic.m`

**Supports:** the honest reporting of unexplained residual mixing, and the
explicit refutation of an intuitive but wrong explanation.

A minority of network pairs exceed R-hat 1.1 (`alpha` 58/153, lengthscale
47/153, `sigma_f2` 11/153). The natural hypothesis is that these are the pairs
with few connections. **This script tested that hypothesis and refuted it.**

Pair sizes span 15–1224 connections (median 450). Spearman correlations between
R-hat and connection count: `alpha` +0.264 (p = 0.001, i.e. *large* pairs
slightly worse), `sigma_f2` −0.153 (n.s.), lengthscale −0.087 (n.s.).

No size-based explanation exists. The manuscript reports the residual as
unexplained rather than offering a story the data does not support.

---

## `run_cap_sensitivity.m`

**Supports:** the Supplement's treatment of the variance bound as a modelling
assumption.

`tau_eta2` sits at its bound for 52.9% of draws at N = 136, so the cap is an
active assumption rather than numerical insurance and must be defended.
(`sigma_gamma2` is not binding: median 0.657, 0.5% at cap.)

Sensitivity analysis at 30 subjects, 1000 iterations, seed 20260722, caps
9 / 16 / 25:

| cap | draws at cap | mean coupling | r vs cap 16 (map) |
|---|---|---|---|
| 9 | 77.9% | 0.1813 | 0.99944 |
| 16 | 34.7% | 0.1834 | — |
| 25 | 6.1% | 0.1837 | 0.99992 |

Results asymptote as the bound loosens, implying cap 16 is already close to the
unconstrained solution. Only 0.135% of connections move by more than 0.10
between cap 9 and cap 16 (192 of 142,506); between cap 25 and 16, 0.010%
(14 connections).

The strongest form of the argument: the connections that move are the
**ambiguous** ones — median reference coupling probability 0.576 (IQR
0.45–0.73) against 0.006 across all connections. Confident assignments do not
move.

**Caveat, stated in the paper:** run at 30 subjects, where the cap binds less
(34.7%) than in the reported 136-subject analysis (52.9%). The inference to 136
is an interpolation, not a measurement.

---

## `run_separation_diagnostic.m`

**Supports:** the bounded-logit prior disclosed in the Supplement, and the
response on manually specified statistical assumptions.

Once the Pólya–Gamma augmentation was corrected, connections that are
quasi-perfectly separated across subjects drove the coupling logit toward ±∞
(ω → 0 for large |ψ|, with `tau_eta2` tracking Σ η² and no anchor). The earlier
augmentation bug had masked this. Monitoring showed `gamma_kl` and `eta_ij`
diverging to roughly ±5 × 10¹¹.

The fix bounds ψ inside the PG draw and caps the two variance parameters:
`psi_max = 12`, `tau_eta2_max = 16`, `sigma_gamma2_max = 16`,
`logit_abs_max = 50`.

This script validates the fix on a 30-subject run and produced
`separation_diagnostic_v4.mat`: max |η| = 19.5, max |γ| = 13.5, graded coupling
uncertainty 17.1%, GP layer healthy, no NaN or Inf.

**A half-Cauchy reparameterisation was considered and rejected.** Working the
fixed-point dynamics shows the learned variance tracks Σ η² regardless of prior
family, so a half-t prior does not restrain *collective* separation. Bounding
the logit is what works.

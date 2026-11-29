"""Reference posterior densities, posterior interval probabilities and
predictive densities.

Writes posterior_predictive.csv, which
bayesplay/tests/posterior_predictive_reference.rs checks `Posterior` and
`Predictive` against. Reuses the integrals of marginals_reference.py (direct
integration checked under bisection and doubled precision); for the
normal x normal and binomial x beta pairs every value is also compared with
its closed form (the posterior is normal or beta, the predictive normal or
beta-binomial), and the script stops on a disagreement.

Predictive densities follow bayesplay's convention: for the effect-size
likelihoods (noncentral_d, noncentral_d2) the predictive is a density over d,
the marginal times sqrt(n) (sqrt(n1 n2 / (n1 + n2)) for d2). The R bayesplay
package returns the marginal itself, a density over t = d sqrt(n).

Regenerate from the repository root with:

    make bayesplay/tests/data/posterior_predictive.csv
"""

from __future__ import annotations

import csv
import sys
from typing import Literal

import marginals_reference as m
import mpmath as mp

Kind = Literal["posterior_density", "posterior_interval", "predictive"]
Case = tuple[Kind, m.Likelihood, m.Prior, float, float]

NAN = float("nan")
INF = float("inf")
CROSS_CHECK = 1e-20

L, P = m.L, m.P

# (kind, likelihood, prior, a, b): kind is posterior_density (at a),
# posterior_interval ([a, b]) or predictive (at observation a).
CASES: list[Case] = []
NN = (L("normal", 0.5, 0.2), P("normal", 0, 1))
FAR = (L("normal", 40.0, 1.0), P("normal", 0, 1))
BB = (L("binomial", 3, 10), P("beta", 2, 3))
BB_NARROW = (L("binomial", 99990, 100000), P("beta", 1, 1))
D = (L("noncentral_d", 0.4, 20), P("normal", 0, 1, NAN, 0, INF))
D2 = (L("noncentral_d2", 0.5, 20, 25), P("normal", 0, 1))
T = (L("noncentral_t", 2.5, 20), P("normal", 0, 1))
VR = (L("variance_ratio", 1.6, 9), P("beta_prime", 0.5))
TC = (L("student_t", 0.5, 0.2, 10), P("cauchy", 0, 1))
for model, points in [(NN, [-1, 0, 0.4, 1, 3]), (FAR, [19, 20, 21]), (BB, [0.1, 0.3, 0.9]),
                      (D, [0.05, 0.3, 1.0]), (VR, [0.5, 1.6, 4.0]), (TC, [0, 0.5, 2])]:
    for x in points:
        CASES.append(("posterior_density", *model, x, NAN))
for model, intervals in [(NN, [(0, 1), (2, INF), (-INF, 0)]), (FAR, [(19, INF), (-INF, 20)]),
                         (BB, [(0.2, 0.5), (0, 0.1)]), (BB_NARROW, [(0, 0.9999), (0.99985, 0.99995)]),
                         (D, [(0, 0.5), (1, INF)]), (D2, [(-INF, 0), (0.2, 0.8)]),
                         (VR, [(1, INF), (0.5, 2)]), (TC, [(0, 1), (-INF, -1)])]:
    for a, b in intervals:
        CASES.append(("posterior_interval", *model, a, b))
for model, observations in [(NN, [0, 0.5, 3]), (BB, [0, 3, 10]), (D, [0, 0.4, 1.5]),
                            (D2, [-0.3, 0.5]), (T, [0, 2.5]), (VR, [0.5, 1.6])]:
    for x in observations:
        CASES.append(("predictive", *model, x, NAN))


def with_observation(lik: m.Likelihood, x: float) -> m.Likelihood:
    family, _, b, c = lik
    return (family, x, b, c)


def ln_marginal(lik: m.Likelihood, prior: m.Prior, lo: float | None = None, hi: float | None = None) -> mp.mpf:
    """ln of the integral of prior x likelihood over the support, or over
    [lo, hi] within it, checked under bisection and doubled precision."""
    def compute(refine: bool) -> mp.mpf:
        s_lo, s_hi = m.integration_range(lik, prior)
        a = s_lo if lo is None else max(s_lo, mp.mpf(lo))
        b = s_hi if hi is None else min(s_hi, mp.mpf(hi))
        ln_mass = m.ln_prior_mass(prior)
        log_f: m.Integrand = lambda x: m.ln_prior(prior, x, ln_mass) + m.ln_likelihood(lik, x)
        return m.ln_quad(log_f, m.break_points(a, b, m.centres(lik, prior), refine))
    v = m.stable(lambda: compute(False))
    w = m.stable(lambda: compute(True))
    if abs(v - w) > CROSS_CHECK * max(1, abs(v)):
        raise RuntimeError(f"{lik} x {prior} on [{lo}, {hi}]: {v} vs refined {w}")
    return v


def effect_size_n(lik: m.Likelihood) -> mp.mpf | None:
    family, _, b, c = lik
    if family == "noncentral_d":
        return mp.mpf(b)
    if family == "noncentral_d2":
        return mp.mpf(b) * c / (mp.mpf(b) + c)
    return None


def generic(kind: Kind, lik: m.Likelihood, prior: m.Prior, a: float, b: float) -> mp.mpf:
    if kind == "posterior_density":
        ln_mass = m.ln_prior_mass(prior)
        return (m.ln_prior(prior, mp.mpf(a), ln_mass) + m.ln_likelihood(lik, mp.mpf(a))
                - ln_marginal(lik, prior))
    if kind == "posterior_interval":
        return ln_marginal(lik, prior, a, b) - ln_marginal(lik, prior)
    lik = with_observation(lik, a)
    n = effect_size_n(lik)
    return ln_marginal(lik, prior) + (mp.log(n) / 2 if n is not None else 0)


def closed_form(kind: Kind, lik: m.Likelihood, prior: m.Prior, a: float, b: float) -> mp.mpf | None:
    """The same value from the conjugate closed forms, where they exist."""
    if lik[0] == "normal" and prior[0] == "normal" and mp.isnan(prior[4]):
        mean, se, mu, sigma = mp.mpf(lik[1]), mp.mpf(lik[2]), mp.mpf(prior[1]), mp.mpf(prior[2])
        v = sigma**2 + se**2
        post_mean, post_sd = (mu * se**2 + mean * sigma**2) / v, sigma * se / mp.sqrt(v)
        if kind == "posterior_density":
            return m.ln_npdf(mp.mpf(a), post_mean, post_sd)
        if kind == "posterior_interval":
            return mp.log(m.normal_mass((mp.mpf(a) - post_mean) / post_sd, (mp.mpf(b) - post_mean) / post_sd))
        return m.ln_npdf(mp.mpf(a), mu, mp.sqrt(v))
    if lik[0] == "binomial" and prior[0] == "beta" and mp.isnan(prior[4]):
        k, n, al, be = mp.mpf(lik[1]), mp.mpf(lik[2]), mp.mpf(prior[1]), mp.mpf(prior[2])
        if kind == "predictive":
            k = mp.mpf(a)
            return (mp.loggamma(n + 1) - mp.loggamma(k + 1) - mp.loggamma(n - k + 1)
                    + mp.log(mp.beta(k + al, n - k + be)) - mp.log(mp.beta(al, be)))
        pa, pb = k + al, n - k + be
        if kind == "posterior_density":
            x = mp.mpf(a)
            return (pa - 1) * mp.log(x) + (pb - 1) * mp.log1p(-x) - mp.log(mp.beta(pa, pb))
        return mp.log(m.beta_mass(pa, pb, max(mp.mpf(a), 0), min(mp.mpf(b), 1)))
    return None


def reference(case: Case) -> tuple[mp.mpf, str | None]:
    kind, lik, prior, a, b = case
    with mp.workdps(30):
        value = generic(kind, lik, prior, a, b)
        exact = closed_form(kind, lik, prior, a, b)
        if exact is not None and abs(value - exact) > CROSS_CHECK * max(1, abs(exact)):
            return value, f"generic {value} vs closed form {exact}"
        return value, None


def main() -> None:
    from multiprocessing import Pool
    with Pool() as pool:
        results = pool.map(reference, CASES, chunksize=1)
    problems = [f"{c}: {p}" for c, (_, p) in zip(CASES, results) if p]
    if problems:
        sys.exit("methods disagree:\n" + "\n".join(problems))
    with open("posterior_predictive.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "likelihood", "l1", "l2", "l3", "prior", "p1", "p2", "p3", "lower", "upper",
                    "a", "b", "ln_value"])
        for (kind, lik, prior, a, b), (value, _) in zip(CASES, results):
            w.writerow([kind, lik[0], *map(repr, lik[1:]), prior[0], *map(repr, prior[1:]),
                        repr(a), repr(b), repr(float(value))])
    print(f"{len(CASES)} rows written to posterior_predictive.csv")


if __name__ == "__main__":
    main()

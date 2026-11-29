"""Reference log marginal likelihoods for random likelihood x prior models.

Writes random_models.csv (same columns as marginals.csv), which
bayesplay/tests/random_models_reference.rs checks `Model::ln_integrate`
against. marginals.csv uses hand-picked parameters; these are drawn at random
(seeded, so the file is reproducible) to exercise the integrator's heuristics
(peak hints, windows, the mode search, tail stepping, the log transform for
far tails) on combinations nobody chose:

* the likelihood family uniformly, with parameters over wide ranges
  (log-uniform scales, sample sizes up to 1e5, binomial n up to 1e6 with k
  often at or next to 0 or n);
* a prior compatible with the likelihood's support (real line: normal,
  Cauchy, t, uniform, but only normal or uniform for the noncentral
  likelihoods, see draw_prior; (0, 1): beta, uniform; (0, inf): beta-prime;
  a point prior occasionally), centred anywhere from on the data to far from
  it, with log-uniform scales;
* with probability 0.4 a truncation: one- or two-sided, sometimes far into a
  tail, sometimes very narrow.

Each reference uses marginals_reference.reference(): the direct integral
checked under bisection and doubled precision, plus the independent method
where one exists (for noncentral likelihoods with normal or uniform priors,
the swapped-order integral alone, checked the same way; see attempt()). Candidates that cannot be referenced reliably (e.g. a
noncentral likelihood with a Cauchy or t prior whose hypergeometric density is
out of reach) are skipped: N_CANDIDATES are drawn in a fixed order, all are
attempted, and the first N_MODELS that succeed are kept, so the output depends
only on SEED. The number skipped, and why, is printed.

Regenerate from the repository root with:

    make bayesplay/tests/data/random_models.csv
"""

from __future__ import annotations

import csv
import math
import random
import sys
from collections import Counter
from multiprocessing import Pool
from typing import Literal

import marginals_reference as m
import mpmath as mp

Support = Literal["real", "unit", "positive"]

SEED = 20261117
N_MODELS = 400
N_CANDIDATES = 600
NAN = float("nan")
INF = float("inf")


def log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def draw_likelihood(rng: random.Random) -> tuple[m.Likelihood, Support]:
    family = rng.choice(["normal", "student_t", "noncentral_t", "noncentral_d",
                         "noncentral_d2", "binomial", "variance_ratio"])
    if family == "normal":
        return m.L("normal", rng.uniform(-50, 50), log_uniform(rng, 1e-3, 1e2)), "real"
    if family == "student_t":
        return (m.L("student_t", rng.uniform(-50, 50), log_uniform(rng, 1e-3, 1e2),
                    log_uniform(rng, 1, 1e4)), "real")
    if family == "noncentral_t":
        return m.L("noncentral_t", rng.uniform(-40, 40), log_uniform(rng, 1, 1e5)), "real"
    if family == "noncentral_d":
        return m.L("noncentral_d", rng.uniform(-3, 3), float(round(log_uniform(rng, 2, 1e5)))), "real"
    if family == "noncentral_d2":
        return (m.L("noncentral_d2", rng.uniform(-3, 3), float(round(log_uniform(rng, 2, 1e4))),
                    float(round(log_uniform(rng, 2, 1e4)))), "real")
    if family == "binomial":
        n = max(1, round(log_uniform(rng, 1, 1e6)))
        if rng.random() < 0.3:
            k = rng.choice([0, min(1, n), max(n - 1, 0), n])
        else:
            k = rng.randint(0, n)
        return m.L("binomial", float(k), float(n)), "unit"
    return m.L("variance_ratio", log_uniform(rng, 1e-3, 1e3), log_uniform(rng, 1, 1e4)), "positive"


def data_location(lik: m.Likelihood) -> tuple[float, float]:
    """Where the likelihood peaks, on the parameter's scale."""
    family, a, b, c = lik
    if family in ("normal", "student_t"):
        return a, b
    if family == "noncentral_t":
        return a, 1.0
    if family == "noncentral_d":
        return a, 1 / math.sqrt(b)
    if family == "noncentral_d2":
        n = b * c / (b + c)
        return a, 1 / math.sqrt(n)
    raise ValueError(f"No real-line location for {family}")


def truncate_real(rng: random.Random, centre: float, scale: float) -> tuple[float, float]:
    """A random truncation around a prior (centre, scale): one- or two-sided,
    sometimes far into a tail, sometimes very narrow."""
    kind = rng.choice(["lower", "upper", "both", "far", "narrow"])
    z = rng.uniform(-3, 3)
    if kind == "lower":
        return centre + z * scale, NAN
    if kind == "upper":
        return NAN, centre + z * scale
    if kind == "both":
        a, b = sorted([centre + z * scale, centre + rng.uniform(-3, 3) * scale])
        return (a, b) if b > a else (a, a + scale)
    if kind == "far":
        side = rng.choice([-1, 1])
        bound = centre + side * rng.uniform(5, 40) * scale
        return (bound, NAN) if side > 0 else (NAN, bound)
    width = scale * log_uniform(rng, 1e-6, 1e-2)
    return centre + z * scale, centre + z * scale + width


def draw_prior(rng: random.Random, lik: m.Likelihood, support: Support) -> m.Prior:
    if rng.random() < 0.05:
        point = {"real": None, "unit": rng.uniform(0.001, 0.999), "positive": log_uniform(rng, 1e-2, 1e2)}[support]
        if point is None:
            location, width = data_location(lik)
            point = location + rng.uniform(-5, 5) * width
        return m.P("point", point)
    truncated = rng.random() < 0.4
    if support == "real":
        location, width = data_location(lik)
        scale = log_uniform(rng, 1e-3, 1e2)
        # anywhere from on the data to far from it
        centre = location + rng.choice([-1, 1]) * log_uniform(rng, 1e-3, 1e2) * max(width, scale)
        if lik[0].startswith("noncentral"):
            # With Cauchy or t priors the only reference method is the direct
            # integral with the hypergeometric density at high precision
            # (over 10 minutes per model), so these use normal and uniform
            # priors (whose swapped-order integral is fast and independent).
            # Noncentral x (truncated) Cauchy is covered by
            # bayesfactor_ttest.csv (660 Bayes factors against a
            # high-precision reference), and noncentral x Cauchy/t by the
            # split-consistency test in random_models_reference.rs.
            family = rng.choice(["normal", "uniform"])
        else:
            family = rng.choice(["normal", "cauchy", "student_t", "uniform"])
        if family == "uniform":
            half = log_uniform(rng, 1e-2, 1e2) * max(width, scale)
            return m.P("uniform", centre - half, centre + half)
        lo, hi = truncate_real(rng, centre, scale) if truncated else (NAN, NAN)
        if family == "student_t":
            return m.P("student_t", centre, scale, log_uniform(rng, 1.05, 100), lo, hi)
        return m.P(family, centre, scale, NAN, lo, hi)
    if support == "unit":
        if rng.random() < 0.2:
            a, b = sorted([rng.random(), rng.random()])
            return m.P("uniform", a, b if b > a else a + 1e-3)
        lo, hi = NAN, NAN
        if truncated:
            a, b = sorted([rng.random(), rng.random()])
            lo, hi = rng.choice([(a, NAN), (NAN, b), (a, b if b > a else min(1, a + 1e-3))])
        return m.P("beta", log_uniform(rng, 0.1, 1e3), log_uniform(rng, 0.1, 1e3), NAN, lo, hi)
    lo, hi = NAN, NAN
    if truncated:
        a, b = sorted([log_uniform(rng, 1e-6, 1e6), log_uniform(rng, 1e-6, 1e6)])
        lo, hi = rng.choice([(a, NAN), (NAN, b), (a, b if b > a else a * 2), (log_uniform(rng, 1e10, 1e100), NAN)])
    return m.P("beta_prime", log_uniform(rng, 0.1, 1e2), NAN, NAN, lo, hi)


def candidates() -> list[m.Case]:
    rng = random.Random(SEED)
    out: list[m.Case] = []
    for _ in range(N_CANDIDATES):
        lik, support = draw_likelihood(rng)
        out.append((lik, draw_prior(rng, lik, support)))
    return out


# The direct integral for a noncentral likelihood evaluates its hypergeometric
# density at high precision at every node (15 s to minutes per model). With
# normal or uniform priors the swapped-order integral (cross-checked against
# the direct one in marginals.csv) is used instead, checked under bisection
# and doubled precision; with Cauchy or t priors the direct integral is the
# only method, and is capped at a lower precision (cases beyond it are
# skipped; bayesfactor_ttest.csv covers Cauchy priors with these likelihoods).
m.MAX_DNT_DPS = 320


def swapped_order(case: m.Case) -> m.Reference:
    lik, prior = case
    with mp.workdps(30):
        coarse = m.second_method(lik, prior)
        refined = m.second_method(lik, prior, refine=True)
        if coarse is None or refined is None:
            raise ValueError(f"No independent method for {lik} x {prior}")
        a = m.stable(coarse)
        b = m.stable(refined)
        if abs(a - b) > m.CROSS_CHECK * max(1, abs(a)):
            return a, "independent+refined", [f"independent integral changes when refined: {a} vs {b}"]
        return a, "independent+refined", []


def attempt(case: m.Case) -> tuple[mp.mpf | None, str, str | None]:
    lik, prior = case
    try:
        if lik[0].startswith("noncentral") and prior[0] in ("normal", "uniform"):
            value, method, problems = swapped_order(case)
        else:
            value, method, problems = m.reference(case)
        if problems:
            return None, method, "; ".join(problems)
        if not math.isfinite(float(value)):
            return None, method, f"non-finite reference {value}"
        return value, method, None
    except Exception as e:  # a model the generator can't reference reliably  # noqa: BLE001
        return None, "skipped", f"{type(e).__name__}: {e}"


def main() -> None:
    cases = candidates()
    with Pool() as pool:
        results = pool.map(attempt, cases, chunksize=1)
    kept: list[tuple[m.Case, mp.mpf, str]] = []
    skipped: Counter[str] = Counter()
    for case, (value, method, reason) in zip(cases, results):
        if value is None:
            # A disagreement between the reference methods is a generator
            # problem worth seeing, not something to skip silently.
            if reason and "vs" in reason:
                sys.exit(f"reference methods disagree for {case}: {reason}")
            assert reason
            skipped[f"{case[0][0]} x {case[1][0]}: {reason.split(':')[0]}"] += 1
            continue
        if len(kept) < N_MODELS:
            kept.append((case, value, method))
    if len(kept) < N_MODELS:
        sys.exit(f"only {len(kept)} usable models of {N_CANDIDATES}; raise N_CANDIDATES")
    with open("random_models.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["likelihood", "l1", "l2", "l3", "prior", "p1", "p2", "p3", "lower", "upper",
                    "ln_marginal", "method"])
        for (lik, prior), value, method in kept:
            w.writerow([lik[0], *map(repr, lik[1:]), prior[0], *map(repr, prior[1:]),
                        repr(float(value)), method])
    print(f"{len(kept)} rows written to random_models.csv (seed {SEED}); skipped candidates:")
    for reason, count in skipped.most_common():
        print(f"  {count:4d}  {reason}")


if __name__ == "__main__":
    main()

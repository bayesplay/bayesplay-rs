"""Adds high-precision references to bfvartest_onesd.csv.

bfvartest integrates with R's integrate(), which loses accuracy as the
likelihood narrows (errors of 1e-5 at n = 100, 0.16 at n = 1000, and -inf
where the truth is +801.8). This computes each log Bayes factor with mpmath,
using the direct integral of marginals_reference.py (checked under bisection
and doubled precision), and writes bfvartest_onesd_reference.csv with a
`reference_log_bf` column, so bayesplay can be checked against an accurate
value on every row and against bfvartest where bfvartest is accurate.

Regenerate from the repository root with:

    make bayesplay/tests/data/bfvartest_onesd_reference.csv
"""

from __future__ import annotations

import csv
import math
import sys
from multiprocessing import Pool

import marginals_reference as m
import mpmath as mp

NAN = float("nan")


def ratio_range(phi_lo: float, phi_hi: float) -> tuple[float, float]:
    """A phi = popsd / sigma interval as a range for r = 1 / phi^2."""
    lower = phi_hi ** -2 if math.isfinite(phi_hi) else NAN
    upper = phi_lo ** -2 if phi_lo > 0 else NAN
    return lower, upper


def ln_marginal(lik: m.Likelihood, prior: m.Prior) -> mp.mpf:
    a = m.direct(lik, prior, refine=False)
    b = m.direct(lik, prior, refine=True)
    if abs(a - b) > m.CROSS_CHECK * max(1, abs(a)):
        raise RuntimeError(f"{lik} x {prior}: direct integral changes when refined: {a} vs {b}")
    return a


def reference(row: dict[str, str]) -> str:
    n, ratio, u = float(row["n"]), float(row["ratio"]), float(row["u"])
    lik = ("variance_ratio", ratio, n - 1, NAN)
    with mp.workdps(30):
        alt = ("beta_prime", u, NAN, NAN, *ratio_range(float(row["alt_lo"]), float(row["alt_hi"])))
        ln_m1 = ln_marginal(lik, alt)
        if row["null_lo"] == "NA":
            ln_m0 = m.ln_likelihood(lik, mp.mpf(1))
        else:
            null = ("beta_prime", u, NAN, NAN, *ratio_range(float(row["null_lo"]), float(row["null_hi"])))
            ln_m0 = ln_marginal(lik, null)
        return repr(float(ln_m1 - ln_m0))


def main() -> None:
    with open("bfvartest_onesd.csv") as f:
        rows = list(csv.DictReader(f))
    with Pool() as pool:
        refs = pool.map(reference, rows, chunksize=1)
    with open("bfvartest_onesd_reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(rows[0].keys()) + ["reference_log_bf"])
        for row, ref in zip(rows, refs):
            w.writerow(list(row.values()) + [ref])
    print(f"{len(rows)} rows written to bfvartest_onesd_reference.csv")


if __name__ == "__main__":
    sys.exit(main())

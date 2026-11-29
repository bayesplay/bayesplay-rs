"""Reference values for rmath's simpler distribution functions.

Writes densities.csv, which rmath/tests/densities_reference.rs checks against:
the log densities dnorm, dt, dcauchy, dbeta, dexp, dunif, dbinom and dchisq,
and the log distribution functions pexp, punif and pbinom (both tails). These
are elementary closed forms, evaluated by mpmath at 50 digits, so one method
suffices. The grids include deep tails and large parameters, where code
built on statrs has been inaccurate elsewhere in this crate.

Regenerate from the repository root with:

    make rmath/tests/data/densities.csv
"""

from __future__ import annotations

import csv
from collections.abc import Callable

import mpmath as mp

mp.mp.dps = 50


def lgamma(x: mp.mpf) -> mp.mpf:
    return mp.loggamma(mp.mpf(x))


ROWS: list[list[str]] = []


def add(function: str, args: list[float], value: mp.mpf) -> None:
    ROWS.append([function, *[repr(float(a)) for a in args] + ["nan"] * (4 - len(args)),
                 repr(float(value))])


for x in [-1e4, -40, -3, 0, 0.5, 3, 40, 1e4, 1e100]:
    for mean, sd in [(0, 1), (2, 0.01), (-5, 100)]:
        x_, m, s = mp.mpf(x), mp.mpf(mean), mp.mpf(sd)
        add("dnorm", [x, mean, sd], -((x_ - m) / s) ** 2 / 2 - mp.log(s) - mp.log(2 * mp.pi) / 2)

for df in [0.5, 1, 2.5, 30, 1e4, 1e6, 1e9]:
    for x in [-1e10, -100, -3, 0, 0.5, 3, 100, 1e10, 1e200]:
        nu, x_ = mp.mpf(df), mp.mpf(x)
        add("dt", [x, df], lgamma((nu + 1) / 2) - lgamma(nu / 2) - mp.log(nu * mp.pi) / 2
            - (nu + 1) / 2 * mp.log1p(x_ * x_ / nu))

for x in [-1e300, -1e160, -1e20, -1, 0, 0.3, 1e20, 1e160, 1e300]:
    for loc, scale in [(0, 1), (3, 0.001), (-2, 1e5)]:
        z = (mp.mpf(x) - loc) / mp.mpf(scale)
        add("dcauchy", [x, loc, scale], -mp.log(mp.pi * scale) - mp.log1p(z * z))

for a, b in [(0.5, 0.5), (1, 1), (2, 5), (0.01, 2), (50, 50), (1e4, 1e4), (3, 200)]:
    for x in [1e-300, 1e-20, 1e-3, 0.2, 0.5, 0.8, 0.999, 1 - 1e-12]:
        a_, b_, x_ = mp.mpf(a), mp.mpf(b), mp.mpf(x)
        add("dbeta", [x, a, b], (a_ - 1) * mp.log(x_) + (b_ - 1) * mp.log1p(-x_)
            - (lgamma(a_) + lgamma(b_) - lgamma(a_ + b_)))

for rate in [1e-5, 1, 1e5]:
    for x in [1e-300, 1e-10, 0.5, 3, 1e4, 1e10]:
        r, x_ = mp.mpf(rate), mp.mpf(x)
        add("dexp", [x, rate], mp.log(r) - r * x_)
        lower = mp.log(-mp.expm1(-r * x_))
        upper = -r * x_
        add("pexp_lower", [x, rate], lower)
        add("pexp_upper", [x, rate], upper)

for lo, hi in [(0, 1), (-1e3, 1e3), (5, 5.000001)]:
    for frac in [1e-12, 0.3, 0.5, 1 - 1e-12]:
        lo_, hi_ = mp.mpf(lo), mp.mpf(hi)
        x = lo_ + (hi_ - lo_) * mp.mpf(frac)
        x_double = float(x)
        x_ = mp.mpf(x_double)
        add("dunif", [x_double, lo, hi], -mp.log(hi_ - lo_))
        add("punif_lower", [x_double, lo, hi], mp.log((x_ - lo_) / (hi_ - lo_)))
        add("punif_upper", [x_double, lo, hi], mp.log((hi_ - x_) / (hi_ - lo_)))

for n, p in [(10, 0.3), (1000, 0.5), (100000, 0.9999), (100000, 1e-6), (50, 0.999999)]:
    for k in sorted({0, 1, n // 2, n - 1, n, int(n * p)}):
        n_, p_, k_ = mp.mpf(n), mp.mpf(p), mp.mpf(k)
        ln_pmf: Callable[[mp.mpf], mp.mpf] = lambda j: (lgamma(n_ + 1) - lgamma(j + 1) - lgamma(n_ - j + 1)
                            + j * mp.log(p_) + (n_ - j) * mp.log1p(-p_))
        add("dbinom", [k, n, p], ln_pmf(k_))
        if n <= 1000:
            lower = mp.fsum(mp.exp(ln_pmf(mp.mpf(j))) for j in range(0, k + 1))
            upper = mp.fsum(mp.exp(ln_pmf(mp.mpf(j))) for j in range(k + 1, n + 1))
            add("pbinom_lower", [k, n, p], mp.log(lower))
            if upper > 0:
                add("pbinom_upper", [k, n, p], mp.log(upper))

for df in [0.5, 1, 3, 30, 1e4, 1e6]:
    for x in [1e-300, 1e-5, 0.5, 3, 30, 1e4, 1e8]:
        k, x_ = mp.mpf(df), mp.mpf(x)
        add("dchisq", [x, df], (k / 2 - 1) * mp.log(x_) - x_ / 2 - k / 2 * mp.log(2) - lgamma(k / 2))

with open("densities.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["function", "a1", "a2", "a3", "a4", "ln_value"])
    w.writerows(ROWS)
print(f"{len(ROWS)} rows written to densities.csv")

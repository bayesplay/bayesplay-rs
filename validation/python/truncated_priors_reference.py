"""Reference log densities of truncated priors.

Writes truncated_priors.csv, which bayesplay/tests/truncated_priors_reference.rs
checks `ln_function` of truncated priors against. A truncated prior's log
density at x is ln f(x) - ln P(lower < X < upper), so this tests the
normalising constant (`truncated_ln_normalization` and the log CDFs under it)
end to end. The grid has intervals far into a tail, tiny intervals, intervals
at the support's ends, and large shapes.

The mass is computed with mpmath (60 digits) two ways, and the script stops if
they disagree:

* from the distribution function, in whichever tail keeps both values small;
* by integrating the density over the interval, scaled by its largest value
  (mpmath's quad uses an absolute tolerance), with break points that close in
  geometrically on both ends.

Regenerate from the repository root with:

    make bayesplay/tests/data/truncated_priors.csv
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Callable
from typing import Optional, Union

import mpmath as mp

Real = Union[float, mp.mpf]
Integrand = Callable[[mp.mpf], mp.mpf]
Case = tuple[str, float, Optional[float], Optional[float], float, float, float]

mp.mp.dps = 60
CROSS_CHECK = 1e-30
INF = float("inf")

# (family, p1, p2, p3, lower, upper, x)
CASES: list[Case] = [
    ("normal", 0, 1, None, 40, INF, 40.5),
    ("normal", 0, 1, None, -INF, -40, -40.5),
    ("normal", 0, 1, None, -1e-10, 1e-10, 0.5e-10),
    ("normal", 0, 1, None, 3, 3 + 1e-7, 3 + 0.5e-7),
    ("normal", 0, 1, None, 0, INF, 1.0),
    ("normal", 0, 1, None, -1, 1, 0.25),
    ("normal", 0, 1, None, 10, 11, 10.2),
    ("normal", 5, 0.01, None, 4.99, INF, 5.0),
    ("normal", 0, 1, None, 1000, INF, 1000.001),
    ("cauchy", 0, 1, None, 1e10, INF, 2e10),
    ("cauchy", 0, 1, None, -1e-8, 1e-8, 0.0),
    ("cauchy", 0, 1, None, 5, 6, 5.5),
    ("cauchy", 0, 0.707, None, 0, INF, 0.3),
    ("cauchy", 0, 1, None, 1e300, INF, 2e300),
    ("student_t", 0, 1, 3, 1e5, INF, 2e5),
    ("student_t", 0, 1, 3, 50, 51, 50.5),
    ("student_t", 0, 1, 3, -INF, -1e3, -2e3),
    ("student_t", 0, 1, 30, 40, INF, 41.0),
    ("student_t", 0, 1, 1e4, 30, INF, 30.1),
    ("student_t", 2, 0.5, 5, 0, 1, 0.5),
    ("beta", 5, 1, None, 0, 1e-70, 5e-71),
    ("beta", 2, 2, None, 0.999999, 1, 0.9999995),
    ("beta", 50, 50, None, 0.9, 1, 0.95),
    ("beta", 0.5, 0.5, None, 0, 1e-20, 5e-21),
    ("beta", 1e4, 1e4, None, 0.45, 0.46, 0.455),
    ("beta", 0.01, 2, None, 1e-20, 1, 0.5),
    ("beta", 3, 200, None, 0.5, 1, 0.6),
    ("beta_prime", 3, None, None, 1e200, INF, 2e200),
    ("beta_prime", 0.5, None, None, 1e20, 4e20, 2e20),
    ("beta_prime", 0.5, None, None, 0, 1e-30, 5e-31),
    ("beta_prime", 2, None, None, 1, 1 + 1e-9, 1 + 0.5e-9),
    ("beta_prime", 4.5, None, None, 0, 1, 0.5),
]


def ln_density(family: str, p1: Real, p2: Real | None, p3: Real | None, x: Real) -> mp.mpf:
    # mpf throughout: as Python floats, p1 - 1 rounds (0.01 - 1 != -0.99).
    x = mp.mpf(x)
    p1 = mp.mpf(p1)
    p2 = mp.mpf(p2) if p2 is not None else None
    p3 = mp.mpf(p3) if p3 is not None else None
    if family == "normal":
        assert p2 is not None
        return -((x - p1) / p2) ** 2 / 2 - mp.log(p2) - mp.log(2 * mp.pi) / 2
    if family == "cauchy":
        assert p2 is not None
        return -mp.log(mp.pi * p2) - mp.log1p(((x - p1) / p2) ** 2)
    if family == "student_t":
        assert p2 is not None and p3 is not None
        nu, z = mp.mpf(p3), (x - p1) / mp.mpf(p2)
        return (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
                - (nu + 1) / 2 * mp.log1p(z * z / nu) - mp.log(p2))
    if family == "beta":
        assert p2 is not None
        return (p1 - 1) * mp.log(x) + (p2 - 1) * mp.log1p(-x) - mp.log(mp.beta(p1, p2))
    if family == "beta_prime":
        return (p1 - 1) * mp.log(x) - 2 * p1 * mp.log1p(x) - mp.log(mp.beta(p1, p1))
    raise ValueError(family)


def betainc(a: Real, b: Real, x: Real) -> mp.mpf:
    """Regularized incomplete beta I_x(a, b). mpmath's betainc where it
    works; where it gives up (deep tails, huge shapes) the series of DLMF
    8.17.8, I_x = x^a (1 - x)^b / (a B(a, b)) sum_n (a + b)_n / (a + 1)_n x^n,
    summed directly (all terms positive) for x below the mean, and the
    mirror image above it."""
    a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    if x <= 0:
        return mp.mpf(0)
    if x >= 1:
        return mp.mpf(1)
    try:
        value = mp.betainc(a, b, 0, x, regularized=True)
        if value > 0:
            return value
    except ValueError:
        pass
    if x > a / (a + b):
        return 1 - betainc(b, a, 1 - x)
    term, total, n = mp.mpf(1), mp.mpf(1), 0
    while term > mp.eps * total:
        term *= x * (a + b + n) / (a + 1 + n)
        total += term
        n += 1
    return mp.exp(a * mp.log(x) + b * mp.log1p(-x) - mp.log(a) - mp.log(mp.beta(a, b))) * total


def tail_masses(family: str, p1: float, p2: float | None, p3: float | None, q: Real) -> tuple[mp.mpf, mp.mpf]:
    """(P(X <= q), P(X > q)), each computed without cancellation."""
    q = mp.mpf(q)
    if family == "normal":
        assert p2 is not None
        z = (q - p1) / mp.mpf(p2)
        return mp.ncdf(z), mp.ncdf(-z)
    if family == "cauchy":
        assert p2 is not None
        z = (q - p1) / mp.mpf(p2)
        upper = mp.atan2(1, z) / mp.pi  # P(C > z), accurate for z of either sign
        return mp.atan2(1, -z) / mp.pi, upper
    if family == "student_t":
        assert p2 is not None and p3 is not None
        nu, z = mp.mpf(p3), (q - p1) / mp.mpf(p2)
        if z == mp.inf:
            return mp.mpf(1), mp.mpf(0)
        if z == -mp.inf:
            return mp.mpf(0), mp.mpf(1)
        small = betainc(nu / 2, mp.mpf(1) / 2, nu / (nu + z * z)) / 2
        return (small, 1 - small) if z < 0 else (1 - small, small)
    if family == "beta":
        assert p2 is not None
        return betainc(p1, p2, q), betainc(p2, p1, 1 - q)
    if family == "beta_prime":
        if q == mp.inf:
            return mp.mpf(1), mp.mpf(0)
        # X / (1 + X) ~ Beta(a, a); the upper tail via 1 / (1 + q) exactly.
        return betainc(p1, p1, q / (1 + q)), betainc(p1, p1, 1 / (1 + q))
    raise ValueError(family)


def mass_from_cdf(family: str, p1: float, p2: float | None, p3: float | None, lo: float, hi: float) -> mp.mpf:
    lower_lo, upper_lo = tail_masses(family, p1, p2, p3, lo)
    lower_hi, upper_hi = tail_masses(family, p1, p2, p3, hi)
    # Subtract within whichever tail is smaller, so the difference is of
    # two small numbers (computed to 60 digits).
    return upper_lo - upper_hi if upper_lo < lower_hi else lower_hi - lower_lo


def mass_by_integration(family: str, p1: float, p2: float | None, p3: float | None, lo: Real, hi: Real) -> mp.mpf:
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    f: Integrand = lambda x: ln_density(family, p1, p2, p3, x)
    if family in ("beta", "beta_prime") and mp.isfinite(hi) and (lo == 0 or hi / lo > 1e3):
        # Near 0 the density goes like x^(a - 1): singular for a < 1, steep
        # for a > 1. Over u = ln x (dx = e^u du) it is smooth: exp((a)u + ...).
        g: Integrand = lambda u: f(mp.exp(u)) + u
        end = mp.log(hi)
        start = mp.log(lo) if lo > 0 else None
        points = {end} | {end - mp.mpf(2) ** k for k in range(-60, 14)}
        if lo > 0:  # unit spacing across a long finite range in u
            points |= {end - k for k in range(1, int(end - mp.log(lo)) + 1)}
        points = sorted(p for p in points if start is None or p > start)
        points = ([start] if start is not None else [mp.ninf]) + points
        if points[-1] != end:
            points.append(end)
        ln_peak = max(g(p) for p in points if mp.isfinite(p))
        total = mp.quad(lambda u: mp.exp(g(u) - ln_peak) if mp.isfinite(u) else mp.mpf(0), points, maxdegree=10)
        return total * mp.exp(ln_peak)
    finite_lo = lo if mp.isfinite(lo) else None
    finite_hi = hi if mp.isfinite(hi) else None
    if finite_lo is not None and finite_hi is not None:
        width = hi - lo
        points = sorted({lo, hi} | {lo + width * mp.mpf(2) ** -k for k in range(1, 120)}
                        | {hi - width * mp.mpf(2) ** -k for k in range(1, 120)})
        if family == "beta" and lo == 0:  # endpoint singularities: close in on 0
            points = sorted(set(points) | {hi * mp.mpf(2) ** -k for k in range(1, 400)})
        if family == "beta_prime" and lo == 0:
            points = sorted(set(points) | {hi * mp.mpf(2) ** -k for k in range(1, 400)})
    else:
        end = finite_lo if finite_lo is not None else finite_hi
        if end is None:
            raise ValueError("Integration needs at least one finite endpoint")
        sign = 1 if finite_lo is not None else -1
        scale = max(abs(end), 1) if family in ("cauchy", "student_t", "beta_prime") else 1 / max(abs(end), 1)
        points = sorted({end} | {end + sign * scale * mp.mpf(2) ** k for k in range(-60, 1100)})
        points = [mp.ninf] + points if sign < 0 else points + [mp.inf]
    ln_peak = max(f(p) for p in points if mp.isfinite(p) and lo < p < hi or p in (lo, hi) and mp.isfinite(p) and mp.isfinite(f(p)))
    total = mp.quad(lambda x: mp.exp(f(x) - ln_peak) if mp.isfinite(x) else mp.mpf(0), points, maxdegree=10)
    return total * mp.exp(ln_peak)


def main() -> None:
    rows: list[list[Union[str, float]]] = []
    problems: list[str] = []
    for family, p1, p2, p3, lo, hi, x in CASES:
        a = mass_from_cdf(family, p1, p2, p3, lo, hi)
        b = mass_by_integration(family, p1, p2, p3, lo, hi)
        if abs(mp.log(a) - mp.log(b)) > CROSS_CHECK * max(1, abs(mp.log(a))):
            problems.append(f"{family}({p1}, {p2}, {p3}) on [{lo}, {hi}]: ln mass {mp.nstr(mp.log(a), 20)} "
                            f"vs integral {mp.nstr(mp.log(b), 20)}")
        value = ln_density(family, p1, p2, p3, x) - mp.log(a)
        rows.append([family, p1, p2 if p2 is not None else "nan", p3 if p3 is not None else "nan",
                     repr(float(lo)), repr(float(hi)), repr(float(x)), repr(float(value)),
                     repr(float(mp.log(a)))])
    if problems:
        sys.exit("methods disagree:\n" + "\n".join(problems))
    with open("truncated_priors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "p1", "p2", "p3", "lower", "upper", "x", "ln_density", "ln_mass"])
        w.writerows(rows)
    print(f"{len(rows)} rows written to truncated_priors.csv")


if __name__ == "__main__":
    main()

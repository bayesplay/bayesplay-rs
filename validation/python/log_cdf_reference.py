"""Reference log tail probabilities for pnorm, pt, pcauchy and pbeta.

Writes log_cdf.csv, which rmath/tests/log_cdf_reference.rs checks the log_p
versions of those functions against, in both tails, over grids that reach far
into the tails (probabilities far below f64::MIN_POSITIVE) and include large
shape parameters.

Each value is computed two ways with mpmath, at 50 digits, and the script
stops if they disagree (relative CROSS_CHECK on the log scale):

* normal: the tail as erfc(z / sqrt 2) / 2, and as the integral of the
  density from z to infinity;
* t: the tail as a regularized incomplete beta (I_{df / (df + z^2)}(df/2, 1/2)
  / 2, from DLMF 8.17.8 on the log scale), and as the integral of the density;
* Cauchy: atan2(1, |z|) / pi for the small tail (1 - that for the other), and
  the integral of the density over y = 1 / x;
* beta: the regularized incomplete beta, I_q(a, b) or I_{1-q}(b, a) for
  whichever tail is smaller (DLMF 8.17.8 on the log scale), and the integral
  of the density over that tail (in ln x, which removes the singularity at 0
  and resolves the sharp edge of a large shape).

The "other tail" near 1 is computed as log1p(-small tail), so both tails keep
full precision.

Regenerate from the repository root with:

    make rmath/tests/data/log_cdf.csv
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Callable
from typing import Union

import mpmath as mp

Real = Union[float, mp.mpf]
Integrand = Callable[[mp.mpf], mp.mpf]
LogTails = tuple[mp.mpf, mp.mpf]
TailCheck = tuple[LogTails, mp.mpf]

mp.mp.dps = 50
CROSS_CHECK = 1e-25

NORMAL_Z = [-1e4, -100.0, -40.0, -38.0, -30.0, -10.0, -3.0, -1.0, -0.1, 0.0,
            0.1, 1.0, 3.0, 10.0, 30.0, 38.0, 40.0, 100.0, 1e4]
T_DF = [0.5, 1.0, 2.5, 10.0, 100.0, 1e4, 1e6]
T_Q = [-1e10, -1e4, -100.0, -10.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 10.0,
       100.0, 1e4, 1e10]
CAUCHY_Q = [-1e300, -1e20, -1e4, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 1e4, 1e20, 1e300]
BETA_SHAPES = [(0.5, 0.5), (1.0, 1.0), (2.0, 5.0), (5.0, 1.0), (1.0, 5.0),
               (50.0, 50.0), (200.0, 3.0), (3.0, 200.0), (1e4, 1e4), (0.01, 2.0)]
BETA_Q = [1e-300, 1e-100, 1e-20, 1e-5, 1e-3, 0.1, 0.3, 0.5, 0.7, 0.9, 0.999,
          1 - 1e-6, 1 - 1e-12]


def ln_betainc(a: mp.mpf, b: mp.mpf, x: mp.mpf) -> mp.mpf:
    """ln I_x(a, b), the regularized incomplete beta, for x below the mean
    a / (a + b). mpmath's betainc where it works; where it gives up (values
    like e^-1.6e7, deep in the tail) DLMF 8.17.8 on the log scale,
        I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) 2F1(a + b, 1; a + 1; x),
    whose 2F1 converges quickly there. (Near the mean with a huge shape the
    2F1 converges too slowly, but there betainc is fine.)"""
    try:
        value = mp.betainc(a, b, 0, x, regularized=True)
        if value > 0:
            return mp.log(value)
    except ValueError:
        pass
    # sum 2F1(a + b, 1; a + 1; x) = sum_n (a + b)_n / (a + 1)_n x^n directly:
    # every term is positive and their ratio is below x < 1.
    term, total, n = mp.mpf(1), mp.mpf(1), 0
    while term > mp.eps * total:
        term *= x * (a + b + n) / (a + 1 + n)
        total += term
        n += 1
    return (a * mp.log(x) + b * mp.log1p(-x) - mp.log(a) - mp.log(mp.beta(a, b))
            + mp.log(total))


def ln_beta_tails(a: mp.mpf, b: mp.mpf, x: mp.mpf) -> LogTails:
    """(ln I_x(a, b), ln(1 - I_x(a, b))), each from the series on whichever
    side of the mean it lies, the other via log1p."""
    if x <= a / (a + b):
        ln_lower = ln_betainc(a, b, x)
        return ln_lower, mp.log1p(-mp.exp(ln_lower))
    ln_upper = ln_betainc(b, a, 1 - x)
    return mp.log1p(-mp.exp(ln_upper)), ln_upper


def tails(small: mp.mpf, which_small_is_lower: bool) -> LogTails:
    """(ln lower, ln upper) from the smaller tail."""
    ln_small = mp.log(small)
    ln_large = mp.log1p(-small)
    return (ln_small, ln_large) if which_small_is_lower else (ln_large, ln_small)


def integrate_tail(log_density: Integrand, start: mp.mpf, direction: int, limit: mp.mpf) -> mp.mpf:
    """Integral of exp(log_density) from `start` outward (direction +1 or -1)
    to `limit`. Break points sit at start + direction w 2^k, where w is the
    local decay scale of the log density at the start (the smaller of
    1 / |slope| and 1 / sqrt|curvature|), so a tail that falls off fast (a
    normal tail at z = 40 drops by e^-40 within 1) or a sharp edge is resolved
    from its first interval."""
    slope = mp.diff(log_density, start)
    curvature = mp.diff(log_density, start, 2)
    widths = [1 / abs(slope)] if slope != 0 else []
    if curvature != 0:
        widths.append(1 / mp.sqrt(abs(curvature)))
    w = min(widths) if widths else mp.mpf(1)
    points = [start]
    for k in range(-10, 200):
        p = start + direction * w * mp.mpf(2) ** k
        if (limit - p) * direction <= 0:
            break
        points.append(p)
    points.append(limit)
    if direction < 0:
        points = points[::-1]
    # mpmath's quad judges convergence by an absolute error, so a tiny
    # integrand (e^-800 at z = 40) would look converged early: scale it to 1
    # at the start.
    ln_scale = log_density(start)
    total = mp.quad(lambda x: mp.exp(log_density(x) - ln_scale), points, maxdegree=12)
    return total * mp.exp(ln_scale)


def normal(z: Real) -> TailCheck:
    z = mp.mpf(z)
    small = mp.ncdf(-abs(z))
    direct = integrate_tail(lambda x: -x * x / 2 - mp.log(2 * mp.pi) / 2, abs(z), 1, mp.inf)
    return tails(small, z < 0), mp.log(direct) - mp.log(small)


def t(q: Real, df: Real) -> TailCheck:
    q, df = mp.mpf(q), mp.mpf(df)
    # P(T > |q|) = I_{df / (df + q^2)}(df / 2, 1 / 2) / 2
    small = mp.exp(ln_beta_tails(df / 2, mp.mpf(1) / 2, df / (df + q * q))[0]) / 2 if q != 0 else mp.mpf(1) / 2
    log_c = mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(df * mp.pi) / 2
    log_density: Integrand = lambda x: log_c - (df + 1) / 2 * mp.log1p(x * x / df)
    direct = integrate_tail(log_density, abs(q), 1, mp.inf) if q != 0 else mp.mpf(1) / 2
    return tails(small, q < 0), mp.log(direct) - mp.log(small)


def cauchy(q: Real) -> TailCheck:
    q = mp.mpf(q)
    small = mp.atan2(1, abs(q)) / mp.pi
    # Over y = 1 / x the tail is int_0^(1/|q|) dy / (pi (1 + y^2)): a
    # quadrature (independent of atan2) that stays well-conditioned at 1e300.
    # (rescaled to t = |q| y in [0, 1], since quad's tolerance is absolute).
    direct = (mp.quad(lambda t: 1 / (mp.pi * (1 + (t / q) ** 2)), [0, 1], maxdegree=12) / abs(q)
              if q != 0 else mp.mpf(1) / 2)
    return tails(small, q < 0), mp.log(direct) - mp.log(small)


def beta(q: Real, a: Real, b: Real) -> TailCheck:
    q, a, b = mp.mpf(q), mp.mpf(a), mp.mpf(b)
    ln_lower, ln_upper = ln_beta_tails(a, b, q)
    lower, upper = mp.exp(ln_lower), mp.exp(ln_upper)
    small_is_lower = lower <= upper
    small = lower if small_is_lower else upper
    # Integrate the small tail directly, as the lower tail of Beta(a, b) at q
    # or of Beta(b, a) at 1 - q, over u = ln x: the integrand
    # exp(a u + (b - 1) ln(1 - e^u)) is smooth there (no x^(a-1) singularity
    # at 0), and break points close in geometrically on the end, where a
    # large shape concentrates the mass within ~1/a.
    sa, sb, y = (a, b, q) if small_is_lower else (b, a, 1 - q)
    log_c = -mp.log(mp.beta(sa, sb))
    end = mp.log(y)
    log_integrand: Integrand = lambda u: log_c + sa * u + (sb - 1) * mp.log1p(-mp.exp(u))
    direct = integrate_tail(log_integrand, end, -1, -mp.inf)
    check = abs(mp.log(direct) - mp.log(small))
    return tails(small, small_is_lower), check


def main() -> None:
    rows: list[list[Union[str, float]]] = []
    problems: list[str] = []

    def add(family: str, params: tuple[float, float], q: float, result: TailCheck) -> None:
        (ln_lower, ln_upper), check = result
        if abs(check) > CROSS_CHECK * max(1, abs(ln_lower), abs(ln_upper)):
            problems.append(f"{family}{params} at {q}: methods differ by {mp.nstr(check, 5)}")
        rows.append([family, *params, q, repr(float(ln_lower)), repr(float(ln_upper))])

    for z in NORMAL_Z:
        add("normal", (0.0, 1.0), z, normal(z))
    for df in T_DF:
        for q in T_Q:
            add("t", (df, float("nan")), q, t(q, df))
    for q in CAUCHY_Q:
        add("cauchy", (0.0, 1.0), q, cauchy(q))
    for a, b in BETA_SHAPES:
        for q in BETA_Q:
            add("beta", (a, b), q, beta(q, a, b))
    if problems:
        sys.exit("methods disagree:\n" + "\n".join(problems))
    with open("log_cdf.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "p1", "p2", "q", "ln_lower", "ln_upper"])
        w.writerows(rows)
    print(f"{len(rows)} rows written to log_cdf.csv")


if __name__ == "__main__":
    main()

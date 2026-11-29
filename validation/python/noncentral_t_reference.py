"""Reference values for the noncentral t density and distribution function.

Writes noncentral_t.csv, which rmath/tests/noncentral_t_reference.rs checks
`dnt` and `pnt` against. The references are computed with mpmath, each by two
independent methods, and the script stops if the two disagree:

* The density:
  - the confluent hypergeometric closed form (Wikipedia, "Noncentral
    t-distribution"), evaluated at whatever precision makes it stable (its two
    terms can cancel across thousands of digits);
  - the integral form f(x) = c * int_0^inf u^df exp(-(u x / sqrt(df) - ncp)^2 / 2
    - u^2 / 2) du (same article; Amos 1964).
* Each tail of the distribution function, from the positive integrand of Amos
  (1964), Biometrika 51, 451-458:
      P(T <= x) = c * int_0^inf Phi(u x / sqrt(df) - ncp) u^(df-1) e^(-u^2/2) du,
  with c = 1 / (2^(df/2 - 1) Gamma(df/2)), and Phi replaced by its complement
  for the upper tail. The tail on the far side of x (the upper tail for x > 0,
  the lower for x < 0) is checked against Witkovsky (2013), arXiv:1306.5294,
  eq. (4), which integrates over the normal variable instead:
      P(T > t; d) = int_{-d}^inf P(chi^2_df < df ((z + d) / t)^2) phi(z) dz,  t > 0,
  and P(T <= -t; d) = P(T > t; -d). (Skipped for df = 1e6, where mpmath's
  incomplete gamma does not converge.) At x = 0 both tails are checked
  against the exact P(T <= 0) = Phi(-ncp), and at x = 1e-9 the upper tail
  against Phi(ncp) - x f(0) + O(x^2), since Witkovsky's integrand degenerates
  to a step there. The two tails must also sum to 1.

None of these share anything with R's pnt()-difference formula or Lenth's
series used by `rmath::pnt`. The density integral is the representation
`rmath::dnt` uses for its fallback, but here it only cross-checks the
hypergeometric value.

Every integrand above is log-concave (a chi or chi-squared density or CDF times
a normal density or CDF of a linear function), so it has a single peak. Each
integral is computed by locating that peak, placing break points by its
curvature, and integrating out to where the integrand has fallen by e^-100 or
more; the script checks that it has. (An earlier version placed break points by
guesswork and missed the peak in some deep tails by up to 0.7 log-units;
raising the precision did not reveal that, which is why the methods are now
cross-checked.)

Boost.Math (noncentral_t_boost.cpp) is recorded as a further second opinion.
Its double-precision values underflow below ~1e-308 and lose relative accuracy
in the far tails, so a disagreement beyond BOOST_TOLERANCE is reported but not
fatal. Boost.Math 1.90.0 is not good enough for this: its left tail
(delta > 0, t < 0) can exceed Phi(-delta), which is impossible (fixed on
develop in boostorg/math#1529, October 2026). Build against develop at the
commit pinned in validation/Dockerfile, or a later release.

Regenerate from the repository root with:

    make rmath/tests/data/noncentral_t.csv
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from multiprocessing import Pool
from collections.abc import Callable
from typing import Literal, Union

import mpmath as mp

Real = Union[float, mp.mpf]
LogValue = tuple[Literal["log"], mp.mpf]
Case = tuple[float, float, float]
Reference = tuple[tuple[mp.mpf, mp.mpf, mp.mpf], list[str]]

DFS = [1.0, 2.5, 10.0, 30.0, 79.0, 300.0, 1e4, 1e6]
NCPS = [-45.0, -39.0, -10.0, -2.0, -0.3, 0.3, 2.0, 10.0, 37.0, 39.0, 45.0]
XS = [-60.0, -30.0, -8.0, -3.2, -1.0, 0.0, 1e-9, 0.5, 1.0, 3.2, 8.0, 30.0, 60.0]

DIGITS = 25  # significant digits successive precisions must agree to
CROSS_CHECK = 1e-20  # relative agreement required between independent methods
BOOST_TOLERANCE = 1e-9  # relative, where Boost's value is a normal double
MIN_DROP = 100  # the log integrand must fall this far at an integration limit


def stable(compute: Callable[[], Union[mp.mpf, LogValue]], start: int = 30, limit: int = 40000) -> mp.mpf:
    """Returns the log of compute(), evaluated at increasing precision until
    two successive results are positive and agree to DIGITS significant digits.
    `compute` returns either a positive value or ("log", log_value). Every
    quantity here is strictly positive, so a zero or negative value means
    cancellation has not yet been resolved."""
    previous = None
    dps = start
    while dps <= limit:
        with mp.workdps(dps):
            value = compute()
            if isinstance(value, tuple):
                current = value[1]
            else:
                current = mp.log(value) if value > 0 else None
            if (
                current is not None
                and previous is not None
                and abs(current - previous) <= mp.mpf(10) ** -DIGITS * max(1, abs(current))
            ):
                return +current
        previous = current
        dps *= 2
    raise RuntimeError("did not converge")


def golden_max(f: Callable[[mp.mpf], mp.mpf], a: mp.mpf, b: mp.mpf, iterations: int = 200) -> mp.mpf:
    """Maximizer of a unimodal f on [a, b]."""
    inv_phi = (mp.sqrt(5) - 1) / 2
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iterations):
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = f(d)
    return c if fc >= fd else d


def ln_integrate_logconcave(log_f: Callable[[mp.mpf], mp.mpf], lo: mp.mpf, search_hi: mp.mpf) -> LogValue:
    """("log", log of the integral of exp(log_f) over [lo, inf)) for a
    log-concave log_f whose maximum lies in [lo, search_hi]."""
    mode = golden_max(log_f, lo, search_hi)
    peak = log_f(mode)
    # Width of the peak: the smaller of the curvature scale (measured just
    # inside the boundary if the mode is on it) and, for a mode on the
    # boundary, the slope scale.
    widths: list[mp.mpf] = []
    h = max(abs(mode), 1) * mp.mpf(10) ** (-mp.mp.dps // 3)
    centre = max(mode, lo + 2 * h)
    d2 = (log_f(centre + h) - 2 * log_f(centre) + log_f(centre - h)) / h**2
    if d2 < 0:
        widths.append(1 / mp.sqrt(-d2))
    d1 = (log_f(mode + h) - peak) / h
    if d1 < 0:
        widths.append(-1 / d1)
    width = min(widths) if widths else (search_hi - lo) / 100

    # Widen each limit (doubling) until the integrand has fallen by e^-MIN_DROP;
    # by log-concavity it only keeps falling beyond that. The curvature can
    # understate the spread, e.g. for a peak next to a log singularity at lo.
    def edge(sign: int) -> tuple[mp.mpf, int]:
        k = 1024
        while True:
            x = mode + sign * k * width
            if sign < 0 and x <= lo:
                return lo, k
            if peak - log_f(x) >= MIN_DROP:
                return x, k
            k *= 2
            if k > 2**200:
                raise RuntimeError(f"integrand has not decayed (mode {mode})")

    (a, ka), (b, kb) = edge(-1), edge(1)
    points = {a, b, mode}
    for sign, limit in ((-1, ka), (1, kb)):
        k = mp.mpf("0.5")
        while k < limit:
            points.add(mode + sign * k * width)
            k *= 2
    points = sorted(p for p in points if a <= p <= b)
    integral = mp.quad(lambda u: mp.exp(log_f(u) - peak), points, maxdegree=10)
    return ("log", peak + mp.log(integral))


def density_hypergeometric(x: Real, df: Real, ncp: Real) -> mp.mpf:
    x, df, ncp = mp.mpf(x), mp.mpf(df), mp.mpf(ncp)
    z = ncp**2 * x**2 / (2 * (x**2 + df))
    a = mp.hyp1f1((df + 1) / 2, mp.mpf(1) / 2, z)
    b = (
        mp.sqrt(2) * ncp * x / mp.sqrt(x**2 + df)
        * mp.exp(mp.loggamma(df / 2 + 1) - mp.loggamma((df + 1) / 2))
        * mp.hyp1f1(df / 2 + 1, mp.mpf(3) / 2, z)
    )
    central = mp.exp(
        mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(mp.sqrt(df * mp.pi))
        - (df + 1) / 2 * mp.log1p(x**2 / df)
    )
    return central * mp.exp(-(ncp**2) / 2) * (a + b)


def density_integral(x: Real, df: Real, ncp: Real) -> LogValue:
    x, df, ncp = mp.mpf(x), mp.mpf(df), mp.mpf(ncp)
    log_c = (1 - df) / 2 * mp.log(2) - mp.log(mp.sqrt(df * mp.pi)) - mp.loggamma(df / 2)

    def log_f(u: mp.mpf) -> mp.mpf:
        if u <= 0:
            return mp.ninf
        return log_c + df * mp.log(u) - (u * x / mp.sqrt(df) - ncp) ** 2 / 2 - u**2 / 2

    return ln_integrate_logconcave(log_f, mp.mpf(0), search_hi(x, df, ncp))


def search_hi(x: mp.mpf, df: mp.mpf, ncp: mp.mpf) -> mp.mpf:
    """An upper bound on where the chi-variable integrands peak: past both the
    chi mode and the point where the normal factor saturates."""
    hi = mp.sqrt(df) + 60
    if x != 0 and ncp / x > 0:
        crossing = ncp * mp.sqrt(df) / x
        hi = max(hi, crossing + 60 * mp.sqrt(df) / abs(x) + 60)
    return hi


def tail_amos(x: Real, df: Real, ncp: Real, lower: bool) -> LogValue:
    """P(T <= x) (lower) or P(T > x)."""
    x, df, ncp = mp.mpf(x), mp.mpf(df), mp.mpf(ncp)
    log_c = -(df / 2 - 1) * mp.log(2) - mp.loggamma(df / 2)
    sign = 1 if lower else -1

    def log_f(u: mp.mpf) -> mp.mpf:
        if u <= 0:
            return mp.ninf if df > 1 else log_c + mp.log(mp.ncdf(-sign * ncp))
        arg = sign * (u * x / mp.sqrt(df) - ncp)
        return log_c + (df - 1) * mp.log(u) - u**2 / 2 + mp.log(mp.ncdf(arg))

    return ln_integrate_logconcave(log_f, mp.mpf(0), search_hi(x, df, ncp))


def tail_witkovsky(t: Real, df: Real, d: Real) -> LogValue:
    """P(T > t; d) for t > 0."""
    t, df, d = mp.mpf(t), mp.mpf(df), mp.mpf(d)

    def log_f(z: mp.mpf) -> mp.mpf:
        w = df * ((z + d) / t) ** 2 / 2
        if w <= 0:
            return mp.ninf
        return mp.log(mp.gammainc(df / 2, 0, w, regularized=True)) + mp.log(mp.npdf(z))

    lo = -d
    return ln_integrate_logconcave(log_f, lo, max(lo, mp.mpf(0)) + 4 * t + 100)


def agree(a: mp.mpf, b: mp.mpf) -> bool:
    return abs(a - b) <= CROSS_CHECK * max(1, abs(a))


def reference(case: Case) -> Reference:
    x, df, ncp = case
    log_pdf = stable(lambda: density_hypergeometric(x, df, ncp), start=40)
    log_cdf = stable(lambda: tail_amos(x, df, ncp, True), limit=240)
    log_ccdf = stable(lambda: tail_amos(x, df, ncp, False), limit=240)
    problems: list[str] = []

    check = stable(lambda: density_integral(x, df, ncp), limit=240)
    if not agree(log_pdf, check):
        problems.append(f"pdf: hypergeometric {log_pdf} vs integral {check}")

    with mp.workdps(60):
        if abs(mp.exp(log_cdf) + mp.exp(log_ccdf) - 1) > mp.mpf(10) ** -DIGITS:
            problems.append(f"tails sum to {mp.exp(log_cdf) + mp.exp(log_ccdf)}")
        if x == 0:
            exact = mp.log(mp.ncdf(-ncp)), mp.log(mp.ncdf(ncp))
            if not (agree(log_cdf, exact[0]) and agree(log_ccdf, exact[1])):
                problems.append(f"tails at 0: {log_cdf}, {log_ccdf} vs {exact}")
    if x != 0 and abs(x) < 1e-6:
        # Witkovsky's chi-squared factor becomes a step ~|x| / sqrt(df) wide
        # and loses accuracy here; use P(T > x) = Phi(ncp) - x f(0) + O(x^2).
        with mp.workdps(60):
            f0 = mp.exp(
                mp.loggamma((df + 1) / 2) - mp.loggamma(mp.mpf(df) / 2)
                - mp.log(mp.sqrt(df * mp.pi)) - mp.mpf(ncp) ** 2 / 2
            )
            upper = mp.log(mp.ncdf(ncp) - x * f0)
            # The O(x^2) term is about x^2 (1 + ncp^2) / 2 relative.
            if abs(log_ccdf - upper) > 10 * x**2 * (1 + ncp**2):
                problems.append(f"near 0: upper tail {log_ccdf} vs expansion {upper}")
    elif x != 0 and df < 1e5:
        if x > 0:
            far, check = log_ccdf, stable(lambda: tail_witkovsky(x, df, ncp), limit=240)
        else:
            far, check = log_cdf, stable(lambda: tail_witkovsky(-x, df, -ncp), limit=240)
        if not agree(far, check):
            problems.append(f"far tail: Amos {far} vs Witkovsky {check}")
    return (log_pdf, log_cdf, log_ccdf), [f"x={x} df={df} ncp={ncp}: {p}" for p in problems]


def run_boost(binary: str, cases: list[Case]) -> list[tuple[float, ...]]:
    lines = "".join(f"{x!r} {df!r} {ncp!r}\n" for x, df, ncp in cases)
    out = subprocess.run([binary], input=lines, capture_output=True, text=True, check=True)
    return [tuple(float(v) for v in line.split()) for line in out.stdout.splitlines()]


def main() -> None:
    binary = sys.argv[1]
    cases = [(x, df, ncp) for df in DFS for ncp in NCPS for x in XS]
    boost = run_boost(binary, cases)
    with Pool() as pool:
        results = pool.map(reference, cases, chunksize=2)

    problems = [p for _, ps in results for p in ps]
    if problems:
        sys.exit("independent methods disagree:\n" + "\n".join(problems))

    disagreements = 0
    rows: list[list[Union[float, str]]] = []
    for (x, df, ncp), (refs, _), boosts in zip(cases, results, boost):
        logs = [float(r) for r in refs]
        for name, log_ref, value in zip(("pdf", "cdf", "ccdf"), logs, boosts):
            if value > sys.float_info.min:
                error = abs(math.exp(log_ref - math.log(value)) - 1)
                if error > BOOST_TOLERANCE:
                    disagreements += 1
                    print(
                        f"Boost {name} differs at x={x} df={df} ncp={ncp}: "
                        f"{value:.17g} vs mpmath exp({log_ref!r}) (rel {error:.2e})",
                        file=sys.stderr,
                    )
        rows.append([x, df, ncp, *(repr(v) for v in logs), *(repr(v) for v in boosts)])

    with open("noncentral_t.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "x", "df", "ncp",
            "log_pdf", "log_cdf", "log_ccdf",
            "boost_pdf", "boost_cdf", "boost_ccdf",
        ])
        writer.writerows(rows)
    print(f"{len(rows)} rows written to noncentral_t.csv; "
          f"{disagreements} Boost values outside {BOOST_TOLERANCE:g}")


if __name__ == "__main__":
    main()

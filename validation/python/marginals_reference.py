"""Reference log marginal likelihoods for likelihood x prior pairs.

Writes marginals.csv, which bayesplay/tests/marginals_reference.rs checks
`Model::ln_integrate` against. The grid covers every likelihood family and
every prior family, truncated priors (including far into a tail), likelihoods
far from the prior, very narrow and very wide likelihoods, and point priors.

Every reference is computed by mpmath in two ways, and the script stops if
they disagree (relative CROSS_CHECK on the log scale):

* "direct": the integral of prior(theta) * likelihood(theta) over the prior's
  support, with break points placed geometrically around the prior's and the
  likelihood's centres, recomputed with every interval bisected at twice the
  precision. For the noncentral t family the likelihood is evaluated from its
  confluent hypergeometric form at a precision that covers its cancellation.
* an independent second method, where one exists:
  - closed forms: normal x normal, normal x uniform, binomial x beta and
    binomial x uniform (all with truncation), and point priors;
  - normal and t likelihoods with normal, uniform, t or Cauchy priors, as scale
    mixtures of normals (t = normal with variance ~ inverse gamma), which makes
    the inner integral a closed form and leaves a 1-D integral over the mixing
    variance;
  - noncentral t / d / d2 likelihoods with normal or uniform priors, by
    swapping the order of integration in T = Z' / S (Amos 1964): the prior
    integral of phi(t s - k theta) is a closed form, leaving a 1-D integral
    over s.
  Pairs with no second method (t likelihood x t or Cauchy prior, the variance
  ratio x beta-prime) rely on the direct integral's own bisection and
  precision check. Noncentral likelihoods whose hypergeometric form would
  need more than MAX_DNT_DPS digits (very large df or ncp) use the
  swapped-order integral alone, likewise checked under bisection and
  doubled precision. The "method" column records which applies.

The R bayesplay package (0.9.4, via R's integrate()) is recorded as a further
opinion where it has the families; it is good to ~1e-6 at best and fails for
extreme models, so disagreements are reported, not fatal.

Regenerate from the repository root with:

    make bayesplay/tests/data/marginals.csv

(R with the bayesplay package is optional; without it that column is NaN.)
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from collections.abc import Callable
from typing import Union

import mpmath as mp
from mpmath.libmp import NoConvergence

Real = Union[float, mp.mpf]
Likelihood = tuple[str, float, float, float]
Prior = tuple[str, Real, Real, float, float, float]
Case = tuple[Likelihood, Prior]
Reference = tuple[mp.mpf, str, list[str]]
Integrand = Callable[[mp.mpf], mp.mpf]

INF = float("inf")
DIGITS = 25  # significant digits each method must be stable to
CROSS_CHECK = 1e-20  # relative agreement required between methods
R_TOLERANCE = 1e-5  # relative, for the R bayesplay column (report only)

# --- the grid ----------------------------------------------------------------
# A case is (likelihood, prior): likelihood = (family, p1, p2, p3),
# prior = (family, p1, p2, p3, lower, upper) with unused values NaN and
# untruncated bounds +-inf (or the family's natural support).

NAN = float("nan")


def L(family: str, a: float, b: float = NAN, c: float = NAN) -> Likelihood:
    return (family, a, b, c)


def P(family: str, a: float = NAN, b: float = NAN, c: float = NAN, lo: float = NAN, hi: float = NAN) -> Prior:
    return (family, a, b, c, lo, hi)


NORMAL_PRIORS = [
    P("normal", 0, 1),
    P("normal", 0, 1, NAN, 0, INF),
    P("normal", 0, 1, NAN, 5, INF),
    P("normal", 0, 10),
    P("normal", 5, 0.001),
]
HEAVY_PRIORS = [
    P("cauchy", 0, 0.707),
    P("cauchy", 0, 0.707, NAN, 0, INF),
    P("cauchy", 0, 1, NAN, -1, 1),
    P("student_t", 0, 1, 3),
    P("student_t", 0, 1, 3, 0.5, INF),
]
UNIFORM_PRIORS = [P("uniform", -2, 2), P("uniform", 0, 100)]
POINT = P("point", 0)

CASES: list[Case] = []
for lik in [L("normal", 0.5, 0.2), L("normal", 2.0, 1.0), L("normal", 40.0, 1.0),
            L("normal", 8.0, 0.01), L("normal", -3.0, 0.5), L("normal", 0.1, 10.0)]:
    for prior in NORMAL_PRIORS + HEAVY_PRIORS + UNIFORM_PRIORS + [POINT]:
        CASES.append((lik, prior))
for lik in [L("student_t", 0.5, 0.2, 10), L("student_t", 3.0, 1.0, 2),
            L("student_t", 30.0, 1.0, 5), L("student_t", 0.2, 0.05, 1)]:
    for prior in [P("normal", 0, 1), P("normal", 0, 1, NAN, 0, INF), P("cauchy", 0, 1),
                  P("student_t", 0, 1, 5), P("uniform", -1, 1), POINT]:
        CASES.append((lik, prior))
NONCENTRAL_PRIORS = [P("normal", 0, 1), P("normal", 0, 0.5, NAN, 0, INF),
                     P("uniform", -2, 2), POINT]
for lik in [L("noncentral_t", 2.5, 20), L("noncentral_t", -1.2, 10),
            L("noncentral_t", 8.0, 99), L("noncentral_t", 30.0, 299),
            L("noncentral_d", 0.4, 20), L("noncentral_d", 1.5, 100),
            L("noncentral_d", -0.2, 1000), L("noncentral_d", 3.0, 10000),
            L("noncentral_d2", 0.5, 20, 25), L("noncentral_d2", 1.2, 50, 60),
            L("noncentral_d2", -0.3, 500, 800)]:
    for prior in NONCENTRAL_PRIORS:
        CASES.append((lik, prior))
for lik in [L("binomial", 3, 10), L("binomial", 50, 100), L("binomial", 0, 20),
            L("binomial", 99990, 100000), L("binomial", 1, 1000)]:
    for prior in [P("beta", 1, 1), P("beta", 2, 3), P("beta", 0.5, 0.5),
                  P("beta", 2, 2, NAN, 0.5, 1), P("beta", 10, 10, NAN, 0.9, 1),
                  P("uniform", 0.2, 0.6), P("point", 0.5)]:
        CASES.append((lik, prior))
for lik in [L("variance_ratio", 1.6, 9), L("variance_ratio", 1.25, 29),
            L("variance_ratio", 0.8, 99), L("variance_ratio", 3.0, 9),
            L("variance_ratio", 0.05, 4)]:
    for prior in [P("beta_prime", 0.5), P("beta_prime", 4.5), P("beta_prime", 0.5, NAN, NAN, 1, INF),
                  P("beta_prime", 2.16, NAN, NAN, 0, 1), P("beta_prime", 0.5, NAN, NAN, 1e20, 4e20),
                  P("point", 1)]:
        CASES.append((lik, prior))


# --- densities ---------------------------------------------------------------

def ln_npdf(x: mp.mpf, m: mp.mpf, s: mp.mpf) -> mp.mpf:
    return -((x - m) / s) ** 2 / 2 - mp.log(s) - mp.log(2 * mp.pi) / 2


def ln_tpdf(z: mp.mpf, nu: mp.mpf) -> mp.mpf:
    return (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
            - (nu + 1) / 2 * mp.log1p(z * z / nu))


def ln_ig(w: mp.mpf, a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """Inverse gamma(a, rate b) log density."""
    return a * mp.log(b) - mp.loggamma(a) - (a + 1) * mp.log(w) - b / w


def upper_normal(z: mp.mpf) -> mp.mpf:
    """P(Z > z), accurate in both tails at mpmath precision."""
    return mp.ncdf(-z)


def normal_mass(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """P(a < Z < b) without cancellation: within one tail as a difference of
    upper tails, and across 0 with erf (which is odd, so both terms are
    positive; 1 - Q(-a) - Q(b) cancels for a tiny interval around 0)."""
    if a >= 0:
        return upper_normal(a) - upper_normal(b)
    if b <= 0:
        return upper_normal(-b) - upper_normal(-a)
    return (mp.erf(b / mp.sqrt(2)) - mp.erf(a / mp.sqrt(2))) / 2


def beta_mass(a: Real, b: Real, lo: Real, hi: Real) -> mp.mpf:
    """I_hi(a, b) - I_lo(a, b) without cancellation: an interval above the
    mean is the mirrored interval of Beta(b, a), where the values are small."""
    a, b = mp.mpf(a), mp.mpf(b)
    if lo >= a / (a + b):
        return mp.betainc(b, a, 1 - hi, 1 - lo, regularized=True)
    return mp.betainc(a, b, lo, hi, regularized=True)


def t_upper(z: mp.mpf, nu: mp.mpf) -> mp.mpf:
    """P(T > z) for z >= 0."""
    return mp.betainc(nu / 2, mp.mpf(1) / 2, 0, nu / (nu + z * z), regularized=True) / 2


def t_mass(a: mp.mpf, b: mp.mpf, nu: mp.mpf) -> mp.mpf:
    def upper(z: mp.mpf) -> mp.mpf:
        return t_upper(z, nu) if z >= 0 else 1 - t_upper(-z, nu)
    if a >= 0:
        return upper(a) - upper(b)
    if b <= 0:
        return upper(-b) - upper(-a)
    return 1 - upper(-a) - upper(b)


def cauchy_mass(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    def upper(z: mp.mpf) -> mp.mpf:  # P(C > z)
        if z == mp.inf:
            return mp.mpf(0)
        if z == -mp.inf:
            return mp.mpf(1)
        return mp.atan2(1, z) / mp.pi
    if a >= 0:
        return upper(a) - upper(b)
    return upper(a) - upper(b) if b > 0 else upper(-b) - upper(-a)


class TooExpensive(Exception):
    """The hypergeometric density would need more than MAX_DNT_DPS digits."""


MAX_DNT_DPS = 4000


def ln_dnt(x: mp.mpf, df: mp.mpf, ncp: mp.mpf) -> mp.mpf:
    """ln noncentral t density from its hypergeometric form. Its two terms
    can cancel across thousands of digits (more than e^z suggests when df is
    large), so the precision is doubled until the sum is positive and two
    successive precisions agree to the working precision."""
    target = mp.mp.dps
    x, df, ncp = mp.mpf(x), mp.mpf(df), mp.mpf(ncp)
    previous, dps = None, target + 10
    while True:
        if dps > MAX_DNT_DPS:
            raise TooExpensive
        with mp.workdps(dps):
            z = ncp**2 * x**2 / (2 * (x**2 + df))
            try:
                a = mp.hyp1f1((df + 1) / 2, mp.mpf(1) / 2, z)
                b = (mp.sqrt(2) * ncp * x / mp.sqrt(x**2 + df)
                     * mp.exp(mp.loggamma(df / 2 + 1) - mp.loggamma((df + 1) / 2))
                     * mp.hyp1f1(df / 2 + 1, mp.mpf(3) / 2, z))
            except NoConvergence:
                raise TooExpensive from None
            current = None
            if a + b > 0:
                current = (mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(df * mp.pi) / 2
                           - (df + 1) / 2 * mp.log1p(x**2 / df) - ncp**2 / 2 + mp.log(a + b))
            if (current is not None and previous is not None
                    and abs(current - previous) <= mp.mpf(10) ** -target * max(1, abs(current))):
                return +current
        previous, dps = current, dps * 2


def noncentral(lik: Likelihood) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """(t, df, k) such that the likelihood is dnt(t, df, k theta)."""
    family, a, b, c = lik
    if family == "noncentral_t":
        return mp.mpf(a), mp.mpf(b), mp.mpf(1)
    if family == "noncentral_d":
        k = mp.sqrt(b)
        return a * k, mp.mpf(b) - 1, k
    n = mp.mpf(b) * c / (mp.mpf(b) + c)
    k = mp.sqrt(n)
    return a * k, mp.mpf(b) + c - 2, k


def ln_likelihood(lik: Likelihood, theta: mp.mpf) -> mp.mpf:
    family, a, b, c = lik
    a, b, c = mp.mpf(a), mp.mpf(b), mp.mpf(c)
    if family == "normal":
        return ln_npdf(a, theta, b)
    if family == "student_t":
        return ln_tpdf((a - theta) / b, mp.mpf(c)) - mp.log(b)
    if family == "binomial":
        if not 0 < theta < 1:
            return mp.ninf
        k, n = mp.mpf(a), mp.mpf(b)
        return (mp.loggamma(n + 1) - mp.loggamma(k + 1) - mp.loggamma(n - k + 1)
                + k * mp.log(theta) + (n - k) * mp.log1p(-theta))
    if family == "variance_ratio":
        if theta <= 0:
            return mp.ninf
        u, df = mp.mpf(a), mp.mpf(b)
        y = df * u / theta
        return (mp.log(df / theta) + (df / 2 - 1) * mp.log(y) - y / 2
                - df / 2 * mp.log(2) - mp.loggamma(df / 2))
    t, df, k = noncentral(lik)
    return ln_dnt(t, df, k * theta)


def support(prior: Prior) -> tuple[mp.mpf, mp.mpf]:
    family, a, b, _, lo, hi = prior
    natural = {"beta": (0, 1), "beta_prime": (0, mp.inf), "uniform": (a, b)}.get(family, (-mp.inf, mp.inf))
    lo = natural[0] if math.isnan(lo) else max(lo, natural[0])
    hi = natural[1] if math.isnan(hi) else min(hi, natural[1])
    return mp.mpf(lo), mp.mpf(hi)


def ln_prior_mass(prior: Prior) -> mp.mpf:
    family, a, b, c, _, _ = prior
    lo, hi = support(prior)
    if family == "normal":
        return mp.log(normal_mass((lo - a) / b, (hi - a) / b))
    if family == "cauchy":
        return mp.log(cauchy_mass((lo - a) / b, (hi - a) / b))
    if family == "student_t":
        return mp.log(t_mass((lo - a) / b, (hi - a) / b, mp.mpf(c)))
    if family == "beta":
        return mp.log(beta_mass(a, b, lo, hi))
    if family == "beta_prime":
        to_beta: Integrand = lambda x: mp.mpf(1) if x == mp.inf else x / (1 + x)
        return mp.log(beta_mass(a, a, to_beta(lo), to_beta(hi)))
    return mp.mpf(0)


def ln_prior(prior: Prior, theta: mp.mpf, ln_mass: mp.mpf) -> mp.mpf:
    # mpf throughout: as Python floats, a - 1 rounds (0.305... - 1 is inexact).
    family, a, b, c, _, _ = prior
    a, b, c = mp.mpf(a), mp.mpf(b), mp.mpf(c)
    lo, hi = support(prior)
    if not lo <= theta <= hi:
        return mp.ninf
    if family == "normal":
        v = ln_npdf(theta, a, b)
    elif family == "cauchy":
        v = -mp.log(mp.pi * b) - mp.log1p(((theta - a) / b) ** 2)
    elif family == "student_t":
        v = ln_tpdf((theta - a) / b, mp.mpf(c)) - mp.log(b)
    elif family == "uniform":
        v = -mp.log(mp.mpf(b) - a)
    elif family == "beta":
        if theta in (0, 1):
            return mp.ninf
        v = (a - 1) * mp.log(theta) + (b - 1) * mp.log1p(-theta) - mp.log(mp.beta(a, b))
    elif family == "beta_prime":
        if theta == 0:
            return mp.ninf
        v = (a - 1) * mp.log(theta) - 2 * a * mp.log1p(theta) - mp.log(mp.beta(a, a))
    else:
        raise ValueError
    return v - ln_mass


# --- integration -------------------------------------------------------------

def centres(lik: Likelihood, prior: Prior) -> list[tuple[mp.mpf, mp.mpf]]:
    """(centre, width) of the likelihood's and the prior's peaks."""
    family, a, b, _ = lik
    if family in ("normal", "student_t"):
        out = [(mp.mpf(a), mp.mpf(b))]
    elif family == "binomial":
        p = mp.mpf(a) / b
        out = [(p, mp.sqrt(max(p * (1 - p), 1 / mp.mpf(b)) / b))]
    elif family == "variance_ratio":
        out = [(mp.mpf(a), a * mp.sqrt(2 / mp.mpf(b)))]
    else:
        t, _f, k = noncentral(lik)
        out = [(t / k, 1 / k)]
    pf, pa, pb, _, _, _ = prior
    if pf in ("normal", "cauchy", "student_t"):
        out.append((mp.mpf(pa), mp.mpf(pb)))
    lo, hi = support(prior)
    for end in (lo, hi):
        if mp.isfinite(end):
            out.append((end, out[0][1]))
    return out


def break_points(lo: mp.mpf, hi: mp.mpf, cs: list[tuple[mp.mpf, mp.mpf]], refine: bool) -> list[mp.mpf]:
    interior: set[mp.mpf] = set()
    for centre, width in cs:
        for k in range(-4, 72):
            for sign in (-1, 1):
                p = centre + sign * width * mp.mpf(2) ** k
                if lo < p < hi:
                    interior.add(p)
        if lo < centre < hi:
            interior.add(centre)
    points = sorted(interior)
    if refine:
        points = sorted(set(points) | {(x + y) / 2 for x, y in zip(points, points[1:])})
    return [lo] + points + [hi]


def ln_quad(log_f: Integrand, points: list[mp.mpf], method: str = "tanh-sinh") -> mp.mpf:
    """ln of the integral of exp(log_f) over the given break points."""
    values = [log_f(p) for p in points if mp.isfinite(p)]
    peak = max(v for v in values if v != mp.ninf)
    total = mp.quad(lambda x: mp.exp(log_f(x) - peak) if mp.isfinite(x) else mp.mpf(0), points, method=method)
    return peak + mp.log(total)


def stable(compute: Callable[[], mp.mpf], start: int = 30, limit: int = 240) -> mp.mpf:
    previous, dps = None, start
    while dps <= limit:
        with mp.workdps(dps):
            current = compute()
            if previous is not None and abs(current - previous) <= mp.mpf(10) ** -DIGITS * max(1, abs(current)):
                return +current
        previous, dps = current, dps * 2
    raise RuntimeError("did not converge")


def integration_range(lik: Likelihood, prior: Prior) -> tuple[mp.mpf, mp.mpf]:
    """The prior's support, clipped where the integrand is negligible: a
    normal prior beyond 60 sd (below e^-1800), and a noncentral likelihood
    beyond 40 widths in ncp, where it has fallen by e^-800 or more (as a
    function of ncp it decays at least like a normal with variance
    ~1 + t^2 / df). Both are far below anything on this grid's scale."""
    lo, hi = support(prior)
    if prior[0] == "normal":
        lo, hi = max(lo, prior[1] - 60 * prior[2]), min(hi, prior[1] + 60 * prior[2])
    if lik[0].startswith("noncentral"):
        t, df, k = noncentral(lik)
        width = mp.sqrt(1 + t**2 / df)
        lo, hi = max(lo, (t - 40 * width) / k), min(hi, (t + 40 * width) / k)
    return mp.mpf(lo), mp.mpf(hi)


def direct(lik: Likelihood, prior: Prior, refine: bool) -> mp.mpf:
    def compute() -> mp.mpf:
        lo, hi = integration_range(lik, prior)
        ln_mass = ln_prior_mass(prior)
        log_f: Integrand = lambda x: ln_prior(prior, x, ln_mass) + ln_likelihood(lik, x)
        return ln_quad(log_f, break_points(lo, hi, centres(lik, prior), refine))
    return stable(compute)


# --- second methods ----------------------------------------------------------

def normal_normal(mean: mp.mpf, se: mp.mpf, prior: Prior) -> mp.mpf:
    """Closed form: N(mean; theta, se) under a (truncated) normal prior."""
    # mpf throughout: as Python floats, sigma**2 is rounded to double precision.
    mu, sigma = mp.mpf(prior[1]), mp.mpf(prior[2])
    lo, hi = support(prior)
    v = sigma**2 + se**2
    m = (mu * se**2 + mean * sigma**2) / v
    s = sigma * se / mp.sqrt(v)
    return ln_npdf(mean, mu, mp.sqrt(v)) + mp.log(normal_mass((lo - m) / s, (hi - m) / s)) - ln_prior_mass(prior)


def normal_uniform(mean: mp.mpf, se: mp.mpf, prior: Prior) -> mp.mpf:
    lo, hi = support(prior)
    return mp.log(normal_mass((lo - mean) / se, (hi - mean) / se)) - mp.log(hi - lo)


def mixture_over_w(log_inner: Integrand, nu: Real) -> mp.mpf:
    """ln int IG(w; nu/2, nu/2) exp(log_inner(w)) dw, over v = ln w."""
    nu = mp.mpf(nu)
    log_f: Integrand = lambda v: ln_ig(mp.exp(v), nu / 2, nu / 2) + v + log_inner(mp.exp(v))
    # IG weights vanish like exp(-nu e^-v / 2) below and decay like
    # e^(-v nu / 2) above, so [-40, 400] holds the mass. The integrand is
    # smooth on unit intervals in v, which suits Gauss-Legendre.
    points = [mp.ninf] + [mp.mpf(k) for k in range(-40, 401)] + [mp.inf]
    return ln_quad(log_f, points, method="gauss-legendre")


def second_method(lik: Likelihood, prior: Prior, refine: bool = False) -> Callable[[], mp.mpf] | None:
    lf, la, lb, lc = lik
    pf, pa, pb, pc, _, _ = prior
    if pf == "point":
        return lambda: ln_likelihood(lik, mp.mpf(pa))
    if lf == "normal":
        mean, se = mp.mpf(la), mp.mpf(lb)
        if pf == "normal":
            return lambda: normal_normal(mean, se, prior)
        if pf == "uniform":
            return lambda: normal_uniform(mean, se, prior)
        if pf in ("cauchy", "student_t"):
            nu = 1 if pf == "cauchy" else pc
            def compute() -> mp.mpf:
                # theta | w ~ N(pa, pb^2 w), truncated to the prior's support.
                return mixture_over_w(lambda w: normal_normal(
                    mean, se, ("normal", mp.mpf(pa), pb * mp.sqrt(w), NAN, prior[4], prior[5])
                ) + ln_prior_mass(("normal", mp.mpf(pa), pb * mp.sqrt(w), NAN, prior[4], prior[5])),
                    nu) - ln_prior_mass(prior)
            return compute
    if lf == "student_t" and pf in ("normal", "uniform"):
        mean, sd, nu = mp.mpf(la), mp.mpf(lb), lc
        if pf == "normal":
            return lambda: mixture_over_w(lambda w: normal_normal(mean, sd * mp.sqrt(w), prior), nu)
        return lambda: mixture_over_w(lambda w: normal_uniform(mean, sd * mp.sqrt(w), prior), nu)
    if lf == "binomial" and pf in ("beta", "uniform"):
        k, n = mp.mpf(la), mp.mpf(lb)
        def compute() -> mp.mpf:
            lo, hi = support(prior)
            a, b = (mp.mpf(pa), mp.mpf(pb)) if pf == "beta" else (mp.mpf(1), mp.mpf(1))
            log_choose = mp.loggamma(n + 1) - mp.loggamma(k + 1) - mp.loggamma(n - k + 1)
            value = (log_choose + mp.log(mp.beta(k + a, n - k + b))
                     + mp.log(beta_mass(k + a, n - k + b, lo, hi)))
            if pf == "beta":
                return value - mp.log(mp.beta(a, b)) - ln_prior_mass(prior)
            return value - mp.log(hi - lo)
        return compute
    if lf.startswith("noncentral") and pf in ("normal", "uniform"):
        def compute() -> mp.mpf:
            t, df, k = noncentral(lik)
            lo, hi = support(prior)
            log_c = mp.log(2) + df / 2 * mp.log(df / 2) - mp.loggamma(df / 2)
            scale = 1 / mp.sqrt(df)
            cs = [(mp.mpf(1), scale)]
            # phi(t s - k theta) = N(theta; t s / k, 1 / k) / k
            tau = 1 / k
            if pf == "normal":
                mu, sigma, ln_mass = mp.mpf(pa), mp.mpf(pb), ln_prior_mass(prior)
                v = sigma**2 + tau**2
                sd = sigma * tau / mp.sqrt(v)
                if t != 0 and k * mu / t > 0:
                    cs.append((k * mu / t, scale))

                def inner(s: mp.mpf) -> mp.mpf:
                    c = t * s / k
                    m = (mu * tau**2 + c * sigma**2) / v
                    return (ln_npdf(mu, c, mp.sqrt(v)) + mp.log(normal_mass((lo - m) / sd, (hi - m) / sd))
                            - ln_mass - mp.log(k))
            else:
                def inner(s: mp.mpf) -> mp.mpf:
                    c = t * s / k
                    return mp.log(normal_mass((lo - c) / tau, (hi - c) / tau)) - mp.log(hi - lo) - mp.log(k)

            def log_f(s: mp.mpf) -> mp.mpf:
                return log_c + df * mp.log(s) - df * s**2 / 2 + inner(s) if s > 0 else mp.ninf
            if t != 0:
                for end in (lo, hi):
                    if mp.isfinite(end) and k * end / t > 0:
                        cs.append((k * end / t, 1 / abs(t)))
            return ln_quad(log_f, break_points(mp.mpf(0), mp.inf, cs, refine))
        return compute
    return None


def reference(case: Case) -> Reference:
    lik, prior = case
    with mp.workdps(30):
        problems: list[str] = []
        if prior[0] == "point":
            value = stable(lambda: ln_likelihood(lik, mp.mpf(prior[1])), start=40)
            return value, "exact", problems
        try:
            a = direct(lik, prior, refine=False)
        except TooExpensive:
            # The hypergeometric likelihood is out of reach (very large df or
            # ncp): use the swapped-order integral, checked under refinement.
            coarse = second_method(lik, prior)
            refined = second_method(lik, prior, refine=True)
            if coarse is None or refined is None:
                raise
            a = stable(coarse)
            b = stable(refined)
            if abs(a - b) > CROSS_CHECK * max(1, abs(a)):
                problems.append(f"independent integral changes when refined: {a} vs {b}")
            return a, "independent+refined", problems
        b = direct(lik, prior, refine=True)
        if abs(a - b) > CROSS_CHECK * max(1, abs(a)):
            problems.append(f"direct integral changes when refined: {a} vs {b}")
        method = "direct"
        second = second_method(lik, prior)
        if second is not None:
            c = stable(second)
            method = "direct+independent"
            if abs(a - c) > CROSS_CHECK * max(1, abs(a)):
                problems.append(f"direct {a} vs independent {c}")
        return a, method, problems


def safe_reference(case: Case) -> Reference:
    try:
        return reference(case)
    except Exception as e:  # report which case failed instead of losing it in the pool
        return mp.nan, "error", [f"{type(e).__name__}: {e}"]


# --- R bayesplay -------------------------------------------------------------


def r_bayesplay(cases: list[Case]) -> list[float]:
    try:
        header = "lik,l1,l2,l3,prior,p1,p2,p3,lo,hi\n"
        body = "".join(
            ",".join([lik[0], *map(str, lik[1:]), prior[0], *map(str, prior[1:])]).replace("nan", "NA") + "\n"
            for lik, prior in cases)
        script = Path(__file__).resolve().parents[1] / "r" / "marginals.R"
        out = subprocess.run(["Rscript", str(script)], input=header + body, capture_output=True, text=True, check=True)
        return [float("nan") if v == "NA" else float(v) for v in out.stdout.split()[1:]]
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"R bayesplay unavailable ({e}); leaving that column NaN", file=sys.stderr)
        return [float("nan")] * len(cases)


def main() -> None:
    r_values = r_bayesplay(CASES)
    with Pool() as pool:
        results = pool.map(safe_reference, CASES, chunksize=1)
    problems = [f"{lik} x {prior}: {p}" for (lik, prior), (_, _, ps) in zip(CASES, results) for p in ps]
    if problems:
        sys.exit("methods disagree:\n" + "\n".join(problems))

    r_disagreements = 0
    with open("marginals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["likelihood", "l1", "l2", "l3", "prior", "p1", "p2", "p3", "lower", "upper",
                    "ln_marginal", "method", "r_bayesplay_ln_marginal"])
        for (lik, prior), (value, method, _), r in zip(CASES, results, r_values):
            value = float(value)
            if math.isfinite(r) and abs(r - value) > R_TOLERANCE * max(1, abs(value)):
                r_disagreements += 1
                print(f"R bayesplay differs for {lik} x {prior}: {r!r} vs {value!r}", file=sys.stderr)
            w.writerow([lik[0], *map(repr, lik[1:]), prior[0], *map(repr, prior[1:]),
                        repr(value), method, repr(r)])
    print(f"{len(CASES)} rows written to marginals.csv; "
          f"{sum(math.isfinite(r) for r in r_values)} R bayesplay values, {r_disagreements} outside {R_TOLERANCE:g}")


if __name__ == "__main__":
    main()

//! Student's t and noncentral t distributions.
//!
//! Parts of this file are Rust translations of R's Mathlib (the `nmath`
//! library, <https://github.com/wch/r-source/tree/trunk/src/nmath>), which is
//! distributed under the GNU General Public License, version 2 or later:
//!
//! * The series part of [`pnt`] is a translation of `nmath/pnt.c`, Copyright
//!   (C) 1998-2015 The R Core Team, "based on AS243 (C) 1989 Royal Statistical
//!   Society".
//! * [`dnt`]'s argument handling, its closed form at `x = 0`, and its fallback
//!   (used only if quadrature fails) are from `nmath/dnt.c`, by Claus Ekstrøm
//!   (2003), Copyright (C) 2003-2015 The R Foundation.
//! * `r_dt_0`, `r_d_0`, `r_d_1`, `r_d_val` and `r_d_clog` are the macros
//!   `R_DT_0`, `R_D__0`, `R_D__1`, `R_D_val` and `R_D_Clog` of `nmath/dpq.h`,
//!   Copyright (C) 2000-2021 The R Core Team.
//! * The constants `M_LN_SQRT_PI` and `M_SQRT_2D_PI` are from R's `Rmath.h`.

use crate::distributions::normal::{dnorm, pnorm};
use crate::error::{Distribution, Error, Result, require_positive};
use crate::special::{ln_1p_minus, ln_gamma_half_ratio, ln_one_minus_exp, stirling_c};

use statrs::distribution::StudentsT;

use statrs::function::gamma::ln_gamma;

// Named as in R's `Rmath.h` (M_LN_SQRT_PI, M_SQRT_2dPI) and C's `float.h`
// (DBL_MIN_EXP, DBL_EPSILON), to match the translated nmath code below.
const M_LN_SQRT_PI: f64 = 0.572_364_942_924_700_1;
const DBL_MIN_EXP: f64 = -1021.0;
const LN_2: f64 = core::f64::consts::LN_2;
const M_SQRT_2D_PI: f64 = 0.797_884_560_802_865_4;
const DBL_EPSILON: f64 = f64::EPSILON; // 2.22e-16, as in R's C headers

/// Density of the noncentral t distribution.
///
/// For `x != 0` this integrates a positive mixture representation
/// (`NoncentralTMixture`), which is accurate to ~1e-12 relative everywhere,
/// including far into the tails (checked in `tests/noncentral_t_reference.rs`).
///
/// The argument handling, the closed form at `x = 0` and the fallback used if
/// the quadrature fails are from R's `dnt()` (`nmath/dnt.c`, Claus Ekstrøm
/// 2003, GPL-2 or later). R evaluates every `x != 0` with
///
///   f(x; df, ncp) = df / x * (F(x sqrt((df + 2) / df); df + 2, ncp) - F(x; df, ncp))
///
pub fn dnt(x: f64, df: f64, ncp: f64, give_log: bool) -> Result<f64> {
    if x.is_nan() || df.is_nan() || ncp.is_nan() {
        return Ok(x + df + ncp);
    }

    if df <= 0.0 {
        return Ok(f64::NAN);
    };

    if ncp == 0.0 {
        return dt(x, df, give_log);
    }

    if !x.is_finite() {
        return Ok(r_d_0(give_log));
    };

    if !df.is_finite() || df > 1e8 {
        return dnorm(x, ncp, 1., give_log);
    }

    // At exactly x = 0 the density has a closed form (the one R's dnt() uses
    // for all |x| <= sqrt(df eps), which drops a term of relative size ~|x ncp|).
    if x == 0.0 {
        let u = ln_gamma_half_ratio(df / 2.) - (M_LN_SQRT_PI + 0.5 * (df.ln() + ncp * ncp));
        return Ok(if give_log { u } else { u.exp() });
    }

    // Everywhere else, integrate the positive mixture. R's formula below
    // differences two pnt() values whose arguments differ by a factor of only
    // ~1 + 1/df, so pnt()'s ~1e-12 absolute error becomes ~1e-12 df / (|x| f)
    // relative (2.6e-7 at df = 1e4), and it fails outright in the far tails
    // and where pnt() used a normal approximation.
    if let Some(accurate) = NoncentralTMixture::new(x, df, ncp).and_then(|m| m.integrate()) {
        return Ok(if give_log { accurate } else { accurate.exp() });
    }

    // --- Fallback if the quadrature fails: translated from R's dnt() ---
    let u = df.ln() - (x.abs()).ln()
        + ((pnt(x * ((df + 2.) / df).sqrt(), df + 2., ncp, true, false)?
            - pnt(x, df, ncp, true, false)?)
        .abs())
        .ln();
    if give_log { Ok(u) } else { Ok(u.exp()) }
}

/// The noncentral-t density as a positive mixture:
///   f(x) = integral_0^inf  s * phi(x s - ncp) * h(s) ds,
/// where s = sqrt(V/df), V ~ chi^2_df has density h(s) (so T = Z'/s, Z' ~ N(ncp, 1)).
/// Every term is positive, so there is no cancellation. The integrand's mode
/// is closed-form; integrating relative to it keeps deep tails from underflowing.
///
/// * **Formula.** Conditioning on `S = s` makes `T` normal with mean `ncp / s`
///   and sd `1 / s`, so its density is `s * phi(x s - ncp)`; averaging over the
///   density of `S` (a scaled chi with `df` degrees of freedom) gives the
///   integral above. This is the "simple integral form" of the density in the
///   Wikipedia article "Noncentral t-distribution", with `u = s sqrt(df)`; that
///   article derives it by differentiating the CDF integral of Amos (1964),
///   "Representations of the central and non-central t distributions",
///   *Biometrika*, 51, 451-458.
struct NoncentralTMixture {
    x: f64,
    ncp: f64,
    chi: ChiScale,
    /// Mode of the integrand in s, and the log integrand there.
    mode: f64,
    peak: f64,
    /// -(d^2/ds^2) of the log integrand at the mode.
    curvature: f64,
}

impl NoncentralTMixture {
    fn new(x: f64, df: f64, ncp: f64) -> Option<Self> {
        // d/ds log integrand = 0  <=>  (df + x^2) s^2 - x*ncp*s - df = 0
        let a = df + x * x;
        let b = x * ncp;
        let mode = (b + (b * b + 4.0 * df * a).sqrt()) / (2.0 * a);
        if !(mode.is_finite() && mode > 0.0) {
            return None;
        }
        let mut mixture = Self {
            x,
            ncp,
            chi: ChiScale::new(df),
            mode,
            peak: 0.0,
            curvature: df / (mode * mode) + a,
        };
        mixture.peak = mixture.log_integrand(mode);
        Some(mixture)
    }

    fn log_integrand(&self, s: f64) -> f64 {
        let z = self.x * s - self.ncp;
        let ln_norm = 0.5 * (2.0 * core::f64::consts::PI).ln();
        // s * phi(z) * h(s), with h written to stay accurate for large df.
        s.ln() - 0.5 * z * z - ln_norm + self.chi.ln_density(s)
    }

    /// The log density by quadrature.
    fn integrate(&self) -> Option<f64> {
        use crate::integration::Quadrature;

        let width = self.curvature.sqrt().recip();
        let attempt = Quadrature {
            lower: (self.mode - 40.0 * width).max(0.0),
            upper: self.mode + 40.0 * width,
            points: vec![self.mode],
            // integrand is scaled to a peak of 1, so abs_tol is effectively relative too;
            // a purely relative tolerance trips the roundoff detector on the ~0 tails
            abs_tol: 1e-13,
            rel_tol: 1e-10,
            ..Default::default()
        }
        .integrate_best_effort(|s: f64| {
            if s <= 0.0 {
                0.0
            } else {
                (self.log_integrand(s) - self.peak).exp()
            }
        })
        .ok()?;
        accept_log_estimate(attempt, self.peak)
    }
}

/// pnt() abandons its series for a normal approximation when df is huge or the
/// Poisson weights exp(-ncp^2/2) would underflow (|ncp| > ~37.6).
///
/// The condition is the one in R's `pnt()` (`nmath/pnt.c`):
/// `df > 4e5 || del*del > 2*M_LN2*(-(DBL_MIN_EXP))`.
fn pnt_uses_normal_approximation(df: f64, ncp: f64) -> bool {
    df > 4e5 || ncp * ncp > -2.0 * LN_2 * DBL_MIN_EXP
}

/// The noncentral t distribution function by direct integration of a positive
/// integrand, for where R's `pnt()` falls back to a normal approximation:
///
///   P(T <= q) = integral_0^inf Phi(q s - ncp) h(s) ds,
///
/// with `s = sqrt(V / df)`, `V ~ chi^2_df` of density `h` (Amos 1964,
/// *Biometrika* 51, 451-458; the same representation as in
/// `NoncentralTMixture`), and `Phi(-(q s - ncp))` for the upper tail. The
/// smaller tail is integrated and the other derived from it, so both are
/// accurate. Returns `None` for `df < 1`, where the integrand is not
/// log-concave, or if the quadrature fails.
fn pnt_by_integration(q: f64, df: f64, ncp: f64, lower_tail: bool, log_p: bool) -> Option<f64> {
    if df < 1.0 {
        return None;
    }
    let chi = ChiScale::new(df);
    let ln_tail = |lower: bool| {
        ln_integrate_log_concave(|s| {
            if s <= 0.0 {
                return f64::NEG_INFINITY;
            }
            let z = q * s - ncp;
            let ln_phi =
                pnorm(if lower { z } else { -z }, 0.0, 1.0, true, true).unwrap_or(f64::NAN);
            chi.ln_density(s) + ln_phi
        })
    };
    let first = ln_tail(lower_tail)?;
    let ln_p = if first > -LN_2 {
        (-ln_tail(!lower_tail)?.exp()).ln_1p()
    } else {
        first
    };
    Some(if log_p { ln_p } else { ln_p.exp() })
}

/// The density of `S = sqrt(V / df)`, `V ~ chi^2_df`:
///
///   h(s) = 2 (df/2)^(df/2) / Gamma(df/2) * s^(df-1) * exp(-df s^2 / 2).
///
/// Its log is written around `s = 1` (`u = s - 1`) so that it stays accurate
/// for large `df`, where the textbook form subtracts terms of size ~df ln df:
///
///   ln h(s) = ln 2 + c(df/2) + df (ln1p(u) - u) - ln1p(u) - df u^2 / 2,
///
/// with `c(a) = a (ln a - 1) - ln Gamma(a)` ([`stirling_c`]). The expansion is
/// used for `df >= 1000` and `|u| < 0.5`; elsewhere the textbook form is
/// accurate enough and cheaper.
struct ChiScale {
    df: f64,
    constant: f64,
}

impl ChiScale {
    fn new(df: f64) -> Self {
        Self {
            df,
            constant: LN_2 + stirling_c(df / 2.0),
        }
    }

    fn ln_density(&self, s: f64) -> f64 {
        let u = s - 1.0;
        if self.df >= 1e3 && u.abs() < 0.5 {
            self.constant + self.df * ln_1p_minus(u) - u.ln_1p() - self.df * u * u / 2.0
        } else {
            // The textbook form (cheaper) is accurate enough for small df, where
            // its cancellation costs ~df eps, and far from 1, where the result
            // is ~df below the peak; unlike ln1p(s - 1) it is exact as s -> 0.
            self.constant + (self.df - 1.0) * s.ln() - self.df * (s * s - 1.0) / 2.0
        }
    }
}

/// `ln` of the integral of `exp(ln_f(s))` over `s > 0`, for a log-concave
/// `ln_f` (so with a single peak). The peak is found by golden-section search,
/// its width from the curvature (or, at the boundary, the slope) there, and the
/// limits are widened until the integrand has fallen by `e^-40` or more, beyond
/// which, by log-concavity, it only keeps falling. The integrand is scaled by
/// its peak so that tiny results keep full relative precision.
fn ln_integrate_log_concave(ln_f: impl Fn(f64) -> f64) -> Option<f64> {
    use crate::integration::Quadrature;
    const DROP: f64 = 40.0;

    // Bracket the peak: a unimodal function that is not larger at 2h than at
    // h peaks in [0, 2h].
    let mut hi = 1.0_f64;
    while ln_f(2.0 * hi) > ln_f(hi) {
        hi *= 2.0;
        if !hi.is_finite() {
            return None;
        }
    }
    let (mut a, mut b) = (0.0, 2.0 * hi);
    let inv_phi = 0.618_033_988_749_894_9;
    let (mut c, mut d) = (b - inv_phi * (b - a), a + inv_phi * (b - a));
    let (mut fc, mut fd) = (ln_f(c), ln_f(d));
    for _ in 0..200 {
        if b - a <= 1e-14 * b {
            break;
        }
        if fc >= fd {
            (b, d, fd) = (d, c, fc);
            c = b - inv_phi * (b - a);
            fc = ln_f(c);
        } else {
            (a, c, fc) = (c, d, fd);
            d = a + inv_phi * (b - a);
            fd = ln_f(d);
        }
    }
    let mode = if fc >= fd { c } else { d };
    let peak = ln_f(mode);
    if !peak.is_finite() {
        return None;
    }

    // Width of the peak, refined once with a step matched to it.
    let mut width = hi;
    for _ in 0..2 {
        let h = 1e-3 * width.min(mode.max(width));
        let centre = mode.max(2.0 * h);
        let curvature = -(ln_f(centre + h) - 2.0 * ln_f(centre) + ln_f(centre - h)) / (h * h);
        let slope = (ln_f(mode + h) - peak) / h;
        let mut w = f64::INFINITY;
        if curvature > 0.0 {
            w = curvature.sqrt().recip();
        }
        if slope < 0.0 {
            w = w.min(-slope.recip());
        }
        if !w.is_finite() || w <= 0.0 {
            break;
        }
        width = w;
    }

    let edge = |sign: f64| {
        let mut k = 1.0_f64;
        loop {
            let x = mode + sign * k * width;
            if x <= 0.0 {
                return (0.0, k);
            }
            if peak - ln_f(x) >= DROP || k > 1e18 {
                return (x, k);
            }
            k *= 2.0;
        }
    };
    let ((lower, k_lower), (upper, k_upper)) = (edge(-1.0), edge(1.0));
    let mut points = vec![mode];
    for (sign, limit) in [(-1.0, k_lower), (1.0, k_upper)] {
        let mut k = 0.5;
        while k < limit {
            let x = mode + sign * k * width;
            if x > lower && x < upper {
                points.push(x);
            }
            k *= 2.0;
        }
    }
    points.retain(|&x| x > lower && x < upper);

    // The integrand peaks at 1 and its integral is at least ~width.
    let integrand = |s: f64| {
        let v = ln_f(s);
        if v == f64::NEG_INFINITY {
            0.0
        } else {
            (v - peak).exp()
        }
    };
    let attempts = [
        (0.0, 1e-12, crate::ToleranceMode::Either),
        (1e-13 * width, 1e-10, crate::ToleranceMode::Both),
    ];
    let mut last = None;
    for (abs_tol, rel_tol, tolerance) in attempts {
        let attempt = Quadrature {
            lower,
            upper,
            points: points.clone(),
            abs_tol,
            rel_tol,
            tolerance,
            ..Default::default()
        }
        .integrate_best_effort(integrand)
        .ok()?;
        if attempt.1.is_none() {
            return accept_log_estimate(attempt, peak);
        }
        last = Some(attempt);
    }
    accept_log_estimate(last?, peak)
}

/// `ln_scale + ln(value)` from a quadrature of a scaled integrand, accepting
/// an estimate that missed its tolerance if its error is negligible next to
/// the log result: below 1e-9 of `|ln_scale|` relative (and 10% in any case).
/// Far into the tails (log densities of ~-6e8, e.g. dnt at ncp = 3.5e4 for
/// t = 100) rounding puts ~1e-8 relative noise into every integrand value,
/// which no tolerance can beat but which is ~1e-17 relative to the log;
/// rejecting it left dnt to underflow to -inf. In ordinary cases the bound is
/// about the requested tolerance, so genuine failures still return `None`.
fn accept_log_estimate(
    (result, failure): (crate::IntegratorResult, Option<crate::IntegrationError>),
    ln_scale: f64,
) -> Option<f64> {
    let usable = result.value > 0.0 && result.value.is_finite();
    let accurate_enough = failure.is_none()
        || result.delta / result.value <= (1e-9 * ln_scale.abs().max(1.0)).min(0.1);
    (usable && accurate_enough).then(|| ln_scale + result.value.ln())
}

/// Distribution function of the noncentral t distribution.
///
/// A translation of R's `pnt()` (`nmath/pnt.c`, Copyright (C) 1998-2015 The R
/// Core Team, GPL-2 or later), keeping its variable names. That routine is
/// based on
///
/// * Algorithm AS 243: Lenth, R. V. (1989). Cumulative distribution function of
///   the non-central t distribution. *Applied Statistics*, 38, 185-189;
/// * Guenther, W. C. (1978). Evaluation of probabilities for the noncentral
///   distributions and the difference of two t-variables with a desk
///   calculator. *J. Statist. Comput. Simul.*, 6, 199-206 (the twin series);
/// * Abramowitz & Stegun 26.7.10 (the normal approximation).
///
/// Differences from R:
///
/// * Where R switches to the normal approximation (`|ncp| > ~37.6` or
///   `df > 4e5`), this integrates instead (`pnt_by_integration`), which is
///   accurate to ~1e-12 relative in either tail; the approximation is kept
///   only as a fallback for `df < 1`.
/// * A requested tail below `PNT_SERIES_MIN` (0.05) is also recomputed by
///   integration: Lenth's series is accurate to ~1e-12 in absolute terms,
///   which left small tails inaccurate relative to themselves (1e-8 at
///   e^-14, `-inf` at e^-53). Both tails are now accurate to ~3e-12 relative
///   on the log scale (`tests/noncentral_t_reference.rs`).
/// * The incomplete beta is `rmath`'s [`pbeta`](crate::pbeta) and the normal
///   distribution function `rmath`'s [`pnorm`] (statrs' versions
///   are inaccurate for tiny arguments and to ~1e-10 respectively).
/// * The result is clamped to [0, 1] (R clamps only at 1).
/// * The series stops as soon as `s <= 0` (R also requires `it > 1`), and
///   where R warns and returns its partial sum on non-convergence, this
///   returns NaN.
///
pub fn pnt(q: f64, df: f64, ncp: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    let itrmax = 1000;
    let errmax = 1e-12;

    let mut tnc = 0.0;

    if q.is_nan() || df.is_nan() || ncp.is_nan() {
        return Ok(f64::NAN);
    }

    if df <= 0.0 {
        return Ok(f64::NAN);
    }

    if ncp == 0.0 {
        return pt(q, df, lower_tail, log_p);
    };

    if q.is_infinite() {
        return Ok(r_dt_0(lower_tail == q.is_sign_negative(), log_p));
    }

    let negdel = q.is_sign_negative();
    let tt = q.abs();

    let del = match q.is_sign_positive() {
        true => ncp,
        false => -ncp,
    };

    if q < 0.0 && ncp > 40.0 && (!log_p || !lower_tail) {
        return Ok(r_dt_0(lower_tail, log_p));
    }

    if pnt_uses_normal_approximation(df, del) {
        // Not in R: R uses the normal approximation below here, which is off
        // by up to ~0.05 (e.g. pnt(60, 1, 45) gives 0.5 for 0.547).
        if let Some(p) = pnt_by_integration(q, df, ncp, lower_tail, log_p) {
            return Ok(p);
        }
        let s = 1.0 / (4.0 * df);
        return pnorm(
            tt * (1.0 - s),
            del,
            1.0_f64.hypot(tt * (2.0 * s).sqrt()),
            lower_tail != negdel,
            log_p,
        );
    }

    let mut x = q * q;

    let mut rxb = df / (x + df);
    x = x / (x + df);

    if x > 0.0 {
        let lambda = del * del;
        let mut p = 0.5 * (-0.5 * lambda).exp();

        if p == 0.0 {
            return Ok(r_dt_0(lower_tail, log_p));
        }

        let mut q = M_SQRT_2D_PI * p * del;
        let mut s = 0.5 - p;
        if s < 1e-7 {
            s = -0.5 * (-0.5 * lambda).exp_m1()
        }

        let mut a = 0.5;
        let b = 0.5 * df;
        rxb = rxb.powf(b);

        let albeta = M_LN_SQRT_PI + ln_gamma(b) - ln_gamma(0.5 + b);

        let mut xodd = crate::distributions::beta::pbeta(x, a, b, true, false)?;

        let mut godd = 2. * rxb * (a * x.ln() - albeta).exp();

        tnc = b * x;

        let mut xeven = if tnc < DBL_EPSILON { tnc } else { 1.0 - rxb };

        let mut geven = tnc * rxb;
        tnc = p * xodd + q * xeven;

        let mut goto_finish = false;

        for it in 1..=itrmax {
            a += 1.0;
            xodd -= godd;
            xeven -= geven;
            godd *= x * (a + b - 1.0) / a;
            geven *= x * (a + b - 0.5) / (a + 0.5);
            p *= lambda / (2 * it) as f64;
            q *= lambda / (2 * it + 1) as f64;
            tnc += p * xodd + q * xeven;
            s -= p;

            if s < -1e-10 {
                goto_finish = true;
                break;
            }

            if s <= 0.0 {
                goto_finish = true;
                break;
            }

            let errbd = 2.0 * s * (xodd - godd);

            if errbd.abs() < errmax {
                goto_finish = true;
                break;
            }

            goto_finish = false
        }

        if !goto_finish {
            return Ok(f64::NAN);
        }
    }

    tnc += pnorm(-del, 0.0, 1.0, true, false)?;

    let lower_tail = lower_tail != negdel;

    // R clamps only at 1; rounding in the series can also leave tnc just below
    // 0, which made the complementary tail exceed 1.
    let x = tnc.clamp(0.0, 1.0);

    // Not in R: Lenth's series is accurate to ~1e-12 absolute, so a small
    // requested tail is not accurate relative to itself (1e-8 relative at
    // e^-14, -inf at e^-53, where e.g. P(T > 0) = 1 - Phi(10) cancels).
    // Below PNT_SERIES_MIN, recompute it by integration, which is accurate to
    // ~1e-12 relative however small the tail.
    let requested = if lower_tail { x } else { 0.5 - x + 0.5 };
    if requested < PNT_SERIES_MIN
        && let Some(p) = pnt_by_integration(q, df, ncp, lower_tail != negdel, log_p)
    {
        return Ok(p);
    }
    match lower_tail {
        true => Ok(r_d_val(log_p, x)),
        false => Ok(r_d_clog(log_p, x)),
    }
}

/// Tails below this from Lenth's series are recomputed by integration. On the
/// noncentral t reference grid the series' relative log error was 3.3e-12
/// for tails above e^-3 (0.05), 1.2e-11 at 0.013 and 1.4e-10 at e^-7.
const PNT_SERIES_MIN: f64 = 0.05;

fn students_t(df: f64) -> Result<StudentsT> {
    require_positive(Distribution::StudentT, "df", df)?;
    StudentsT::new(0.0, 1.0, df).map_err(|_| Error::InvalidParameter {
        distribution: Distribution::StudentT,
        parameter: "df".into(),
        value: df,
        requirement: "rejected by statrs".into(),
    })
}

/// Density of Student's t,
///
///   ln f(x) = ln Gamma((df + 1) / 2) - ln Gamma(df / 2) - ln(df pi) / 2
///             - (df + 1) / 2 ln1p(x^2 / df),
///
/// with the gamma ratio from `ln_gamma_half_ratio` (no cancellation at large
/// df) and `ln1p(x^2 / df)` as `2 ln|x| - ln df + ln1p(df / x^2)` once `x^2`
/// would overflow. statrs' `StudentsT`, used here before, switched to a normal
/// density at very large df (-5e19 for the truth -1.27e10 at df = 1e9,
/// x = 1e10), was off by 1.6e-8 at df = 1e9 near the centre and 8e-10 at
/// df = 1e6, and returned -inf at x = 1e200.
pub fn dt(x: f64, df: f64, log_p: bool) -> Result<f64> {
    students_t(df)?;
    if df.is_infinite() {
        return dnorm(x, 0.0, 1.0, log_p);
    }
    let ln_density = if x.is_nan() {
        f64::NAN
    } else {
        let z2 = x * x / df;
        let ln_kernel = if z2 < 1e300 {
            z2.ln_1p()
        } else {
            2.0 * x.abs().ln() - df.ln() + ((df / x.abs()) / x.abs()).ln_1p()
        };
        ln_gamma_half_ratio(df / 2.0)
            - 0.5 * (df * core::f64::consts::PI).ln()
            - 0.5 * (df + 1.0) * ln_kernel
    };
    Ok(if log_p { ln_density } else { ln_density.exp() })
}

/// Distribution function of Student's t.
///
/// From `P(T > |q|) = I_x(df / 2, 1 / 2) / 2` with `x = df / (df + q^2)`
/// (DLMF 8.17.1, via the relation of t to the beta distribution), evaluated
/// by `ln_beta_tails` (in `distributions::beta`) with
/// `1 - x = q^2 / (df + q^2)` computed directly. Both tails are accurate on
/// the log scale however small; statrs' `StudentsT`, used here before,
/// underflowed to `-inf` (e.g. `ln P(T <= -1e10)` for df = 2.5, truly -57.9),
/// returned 0 for tails just below 1, and was off by up to 9e-10 at
/// df = 1e6.
pub fn pt(q: f64, df: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    students_t(df)?;
    if q.is_nan() {
        return Ok(f64::NAN);
    }
    let ln_upper = ln_t_upper_tail(q.abs(), df);
    let (ln_small, ln_large) = (ln_upper, ln_one_minus_exp(ln_upper));
    // The small tail is the lower one for q < 0.
    let ln_p = if lower_tail == (q < 0.0) {
        ln_small
    } else {
        ln_large
    };
    Ok(if log_p { ln_p } else { ln_p.exp() })
}

/// `ln P(T > z)` for `z >= 0`.
fn ln_t_upper_tail(z: f64, df: f64) -> f64 {
    if z == 0.0 {
        return -LN_2;
    }
    if z.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let zz = z * z;
    let (x, y) = if zz.is_finite() {
        (df / (df + zz), zz / (df + zz))
    } else {
        // z^2 overflows: x = df / z^2 to first order, and y = 1 to rounding.
        ((df / z) / z, 1.0)
    };
    crate::distributions::beta::ln_beta_tails(df / 2.0, 0.5, x, y).0 - LN_2
}

// The helpers below are the macros R_DT_0, R_D__0, R_D__1, R_D_val and
// R_D_Clog from R's `nmath/dpq.h` (Copyright (C) 2000-2021 The R Core Team,
// GPL-2 or later), with `lower_tail` / `log_p` passed explicitly.
fn r_dt_0(lower_tail: bool, log_p: bool) -> f64 {
    match lower_tail {
        true => r_d_0(log_p),
        false => r_d_1(log_p),
    }
}

fn r_d_0(log_p: bool) -> f64 {
    match log_p {
        true => f64::NEG_INFINITY,
        false => 0.0,
    }
}

fn r_d_1(log_p: bool) -> f64 {
    match log_p {
        true => 0.0,
        false => 1.0,
    }
}

fn r_d_val(log_p: bool, x: f64) -> f64 {
    match log_p {
        true => x.ln(),
        false => x,
    }
}

fn r_d_clog(log_p: bool, p: f64) -> f64 {
    match log_p {
        true => (-p).ln_1p(),
        false => 0.5 - p + 0.5,
    }
}

/// Distribution function of a location-scale t: `X = mean + sd * T`, `T ~ t(df)`.
pub fn pt_scaled(
    q: f64,
    mean: f64,
    sd: f64,
    df: f64,
    lower_tail: bool,
    log_p: bool,
) -> Result<f64> {
    pt((q - mean) / sd, df, lower_tail, log_p)
}

/// Density of a location-scale t: `X = mean + sd * T`, `T ~ t(df)`.
pub fn dt_scaled(x: f64, mean: f64, sd: f64, df: f64, log: bool) -> Result<f64> {
    let density = dt((x - mean) / sd, df, log)?;
    Ok(if log { density - sd.ln() } else { density / sd })
}

// write some tests
#[cfg(test)]
mod tests {

    use super::*;
    use approx_eq::assert_approx_eq;
    use statrs::distribution::{Continuous, ContinuousCDF};

    #[test]
    fn noncentral_density_far_tail_is_smooth_and_matches_integral_reference() {
        // Reference values from R: integrating the positive mixture representation
        // at high precision (R's own dt(ncp=) returns cancellation noise here:
        // 5.5e-13 and 9.0e-14 where the true values are 3.269e-13 and 2.067e-31).
        let df = 79.0;
        for (ncp_over_sqrt_n, expected) in [
            (0.2, 3.021158e-6),
            (0.5, 3.269087e-13),
            (1.0, 2.067437e-31),
            (2.0, 1.15111e-92),
        ] {
            let got = dnt(-3.2, df, ncp_over_sqrt_n * 80f64.sqrt(), false).unwrap();
            assert!(
                (got / expected - 1.0).abs() < 1e-5,
                "ncp={ncp_over_sqrt_n}: {got:e} vs {expected:e}"
            );
        }
        // log density decreases monotonically through the former noise floor
        let logs: Vec<f64> = (0..300)
            .map(|i| dnt(-3.2, df, i as f64 * 0.01 * 80f64.sqrt(), true).unwrap())
            .collect();
        assert!(logs.windows(2).all(|w| w[1] <= w[0] + 1e-9));
    }

    #[test]
    fn noncentral_density_is_accurate_across_pnt_normal_approximation_seam() {
        // log dt(30, 19, ncp) from the positive mixture representation in R
        // (integrate(), rel.tol = 1e-13). pnt() switches to a normal
        // approximation above ncp ~ 37.6, which the density must not inherit.
        for (ncp, expected) in [
            (5.0, -2.322_098_698_483e1),
            (30.0, -2.530_805_012_800),
            (35.0, -3.011_343_477_453),
            (38.0, -3.733_746_820_726),
            (40.0, -4.383_316_622_106),
            (45.0, -6.561_258_410_337),
        ] {
            let got = dnt(30.0, 19.0, ncp, true).unwrap();
            assert!(
                (got - expected).abs() < 1e-9,
                "ncp={ncp}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn scaled_helpers_apply_location_scale_and_log_jacobian() {
        let expected = dt(0.5, 7.0, false).unwrap() / 3.0;
        for log in [false, true] {
            let got = dt_scaled(5.5, 4.0, 3.0, 7.0, log).unwrap();
            let want = if log { expected.ln() } else { expected };
            assert!((got - want).abs() < 1e-12);
        }
        for lower_tail in [false, true] {
            for log_p in [false, true] {
                let got = pt_scaled(5.5, 4.0, 3.0, 7.0, lower_tail, log_p).unwrap();
                assert_eq!(got, pt(0.5, 7.0, lower_tail, log_p).unwrap());
            }
        }
    }

    #[test]
    fn integrated_tails_respect_reflection_and_complement() {
        // Where R's pnt() would use its normal approximation, pnt integrates.
        // Accuracy is checked against references in tests/noncentral_t_reference.rs;
        // here: P(T <= q; d) = P(T >= -q; -d), the tails sum to 1, and the log
        // scale agrees with the linear one.
        for (df, ncp, q) in [(1e6, 2.0, 1.0), (10.0, 40.0, 39.0), (1.0, -45.0, 30.0)] {
            assert!(pnt_uses_normal_approximation(df, ncp));
            for lower_tail in [false, true] {
                let p = pnt(q, df, ncp, lower_tail, false).unwrap();
                let reflected = pnt(-q, df, -ncp, !lower_tail, false).unwrap();
                assert!((p - reflected).abs() <= 1e-15, "{p} != {reflected}");
                let complement = pnt(q, df, ncp, !lower_tail, false).unwrap();
                assert!((p + complement - 1.0).abs() <= 1e-15);
                let log_p = pnt(q, df, ncp, lower_tail, true).unwrap();
                assert!((log_p.exp() - p).abs() <= 1e-15 * p.max(1e-300));
            }
        }
    }

    #[test]
    fn noncentral_infinite_quantiles_and_nan() {
        for df in [5.0, 1e6, f64::INFINITY] {
            for ncp in [-2.0, 0.0, 2.0] {
                for q in [f64::NEG_INFINITY, f64::INFINITY] {
                    for lower_tail in [false, true] {
                        let want: f64 = if lower_tail == (q > 0.0) { 1.0 } else { 0.0 };
                        assert_eq!(pnt(q, df, ncp, lower_tail, false).unwrap(), want);
                        assert_eq!(pnt(q, df, ncp, lower_tail, true).unwrap(), want.ln());
                    }
                }
            }
        }
        assert!(pnt(f64::NAN, 5.0, 2.0, true, false).unwrap().is_nan());
    }

    #[test]
    fn central_log_tails_preserve_small_probabilities() {
        let small = pt(-1e4, 5.0, true, false).unwrap();
        assert!(small > 0.0 && small < f64::EPSILON);
        assert_eq!(pt(-1e4, 5.0, true, true).unwrap(), small.ln());
        assert_eq!(pt(1e4, 5.0, false, true).unwrap(), small.ln());
        assert_eq!(pt(1e4, 5.0, true, true).unwrap(), (-small).ln_1p());
        assert_eq!(pt(-1e4, 5.0, false, true).unwrap(), (-small).ln_1p());
    }

    #[test]

    fn test_dt() {
        let x = 1.0;
        let df = 2.0;
        let want = dt(x, df, false).unwrap();
        let got = statrs::distribution::StudentsT::new(0.0, 1.0, df)
            .unwrap()
            .pdf(x);
        assert_approx_eq!(want, got);
    }

    #[test]
    fn test_pt() {
        let x = 1.0;
        let df = 2.0;
        let lower_tail = true;
        let want = pt(x, df, lower_tail, false).unwrap();
        let got = statrs::distribution::StudentsT::new(0.0, 1.0, df)
            .unwrap()
            .cdf(x);
        assert_approx_eq!(want, got);
    }

    #[test]
    fn test_pt2() {
        let x = 1.0;
        let df = 5.0;
        let lower_tail = false;
        let want = pt(x, df, lower_tail, false).unwrap();
        let got = 1.0
            - statrs::distribution::StudentsT::new(0.0, 1.0, df)
                .unwrap()
                .cdf(x);
        println!("want: {}, got: {}", want, got);
        assert_approx_eq!(want, got);
    }
}

use super::{Quadrature, ToleranceMode};
use crate::special::ln_one_minus_exp;

/// Returns the log probability mass of a continuous distribution on
/// `[lower, upper]`. Log CDF values retain precision for intervals far into
/// a tail, such as a standard normal truncated above 40.
///
/// `ln_cdf(x, lower_tail)` must return `ln P(X <= x)` (lower tail) or
/// `ln P(X > x)`, and `ln_density` the untruncated log density. Returns `-inf`
/// for an empty interval and NaN for a NaN bound.
///
/// When subtracting nearly equal CDF values would lose precision, integrate
/// the density directly. If quadrature fails, use the CDF difference.
/// An error from either callback propagates to the caller.
pub fn truncated_ln_normalization<E>(
    lower: f64,
    upper: f64,
    mut ln_cdf: impl FnMut(f64, bool) -> Result<f64, E>,
    ln_density: impl Fn(f64) -> Result<f64, E>,
) -> Result<f64, E> {
    if lower.is_nan() || upper.is_nan() {
        return Ok(f64::NAN);
    }
    if lower >= upper {
        return Ok(f64::NEG_INFINITY);
    }
    Ok(match (lower.is_infinite(), upper.is_infinite()) {
        (true, true) => 0.0,
        (false, true) => ln_cdf(lower, false)?,
        (true, false) => ln_cdf(upper, true)?,
        (false, false) => {
            // Subtract within whichever tail keeps both terms small, so the
            // difference does not cancel.
            let ln_lower = ln_cdf(lower, true)?;
            let (ln_big, ln_small) = if ln_lower <= -std::f64::consts::LN_2 {
                (ln_cdf(upper, true)?, ln_lower)
            } else {
                (ln_cdf(lower, false)?, ln_cdf(upper, false)?)
            };
            // Beyond a bounded distribution's support, both log tails are -inf.
            if ln_big == f64::NEG_INFINITY && ln_small == f64::NEG_INFINITY {
                return Ok(f64::NEG_INFINITY);
            }
            let difference = ln_big + ln_one_minus_exp(ln_small - ln_big);
            if ln_small - ln_big > -NARROW_INTERVAL_LN
                && let Some(integral) = ln_integrate_narrow(lower, upper, &ln_density)?
            {
                integral
            } else {
                difference
            }
        }
    })
}

/// When the two tails of a truncation interval agree to within this (on the
/// log scale), their difference would lose `-log10(NARROW_INTERVAL_LN)` or more
/// digits, and the mass is integrated instead.
const NARROW_INTERVAL_LN: f64 = 0.01;

/// `ln` of the integral of `exp(ln_density)` over a narrow finite interval,
/// scaled to the density at its midpoint; `None` if the quadrature fails.
fn ln_integrate_narrow<E>(
    lower: f64,
    upper: f64,
    ln_density: &impl Fn(f64) -> Result<f64, E>,
) -> Result<Option<f64>, E> {
    let scale = ln_density(0.5 * (lower + upper))?;
    if !scale.is_finite() {
        return Ok(None);
    }
    let mut error = None;
    let result = Quadrature {
        lower,
        upper,
        abs_tol: 0.0,
        rel_tol: 1e-13,
        tolerance: ToleranceMode::Either,
        ..Default::default()
    }
    .integrate(|x| match ln_density(x) {
        Ok(v) => (v - scale).exp(),
        Err(e) => {
            error.get_or_insert(e);
            f64::NAN
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(result
        .ok()
        .filter(|r| r.value > 0.0 && r.value.is_finite())
        .map(|r| scale + r.value.ln()))
}

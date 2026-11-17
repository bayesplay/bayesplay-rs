//! Special-function helpers shared by the distributions: log-gamma
//! differences without cancellation (from Stirling's series), and log-scale
//! identities. Written for this crate from standard formulas (DLMF 5.11.1 for
//! Stirling's series); see each item.

use statrs::function::gamma::ln_gamma;

pub(crate) fn stirling_c(a: f64) -> f64 {
    if a >= STIRLING_MIN {
        0.5 * a.ln() - 0.5 * LN_2PI - stirling_remainder(a)
    } else {
        a * (a.ln() - 1.0) - ln_gamma(a)
    }
}

/// `ln Gamma(a + 1/2) - ln Gamma(a)`, accurate for large `a` (via
/// [`stirling_c`]) where the two terms are nearly equal.
pub(crate) fn ln_gamma_half_ratio(a: f64) -> f64 {
    if a >= STIRLING_MIN {
        a * (0.5 / a).ln_1p() + 0.5 * (a + 0.5).ln() - 0.5 - stirling_c(a + 0.5) + stirling_c(a)
    } else {
        ln_gamma(a + 0.5) - ln_gamma(a)
    }
}

pub(crate) fn ln_1p_minus(u: f64) -> f64 {
    if u.abs() >= 0.1 {
        return u.ln_1p() - u;
    }
    let mut power = -u * u;
    let mut sum = 0.0;
    let mut k = 2.0;
    loop {
        let term = power / k;
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() {
            return sum;
        }
        power *= -u;
        k += 1.0;
    }
}

/// Stirling's series is used for shapes at least this large; the terms kept
/// in [`stirling_remainder`] then leave an error below 1e-18.
pub(crate) const STIRLING_MIN: f64 = 50.0;

pub(crate) const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// `R(z) = ln Gamma(z) - [(z - 1/2) ln z - z + ln(2 pi) / 2]`, from Stirling's
/// series (DLMF 5.11.1), for `z >= STIRLING_MIN`.
pub(crate) fn stirling_remainder(z: f64) -> f64 {
    let (r, r2) = (z.recip(), z.recip().powi(2));
    r * (1.0 / 12.0 - r2 * (1.0 / 360.0 - r2 * (1.0 / 1260.0 - r2 / 1680.0)))
}

/// `ln(1 - exp(x))` for `x <= 0`, accurate near 0 and very negative (the
/// `log1mexp` of Maechler 2012; R's `R_Log1_Exp`).
pub(crate) fn ln_one_minus_exp(x: f64) -> f64 {
    if x > -core::f64::consts::LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

use crate::error::{Distribution, Result, require_positive};
use crate::special::{STIRLING_MIN, ln_1p_minus, stirling_c};
use statrs::function::gamma::ln_gamma;

/// Chi-squared density, `x^(a - 1) e^(-x / 2) / (2^a Gamma(a))` with
/// `a = df / 2`.
pub fn dchisq(x: f64, df: f64, log: bool) -> Result<f64> {
    require_positive(Distribution::ChiSquared, "df", df)?;
    let a = df / 2.0;
    let ln_density = if x.is_nan() {
        f64::NAN
    } else if x < 0.0 || x.is_infinite() {
        f64::NEG_INFINITY
    } else if x == 0.0 {
        if a < 1.0 {
            f64::INFINITY
        } else if a > 1.0 {
            f64::NEG_INFINITY
        } else {
            -core::f64::consts::LN_2
        }
    } else if a >= STIRLING_MIN {
        // ln y - (y - 1): via ln_1p_minus near y = 1, where it cancels;
        // directly further out (y - 1 rounds to -1 for tiny x).
        let y = x / df;
        let core = if (y - 1.0).abs() < 0.5 {
            ln_1p_minus(y - 1.0)
        } else {
            y.ln() - (y - 1.0)
        };
        a * core - x.ln() + stirling_c(a)
    } else {
        (a - 1.0) * x.ln() - x / 2.0 - a * core::f64::consts::LN_2 - ln_gamma(a)
    };
    Ok(if log { ln_density } else { ln_density.exp() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_matches_known_value() {
        assert!((dchisq(4.0, 3.0, false).unwrap() - 0.107_981_933_026_376_14).abs() < 1e-15);
        assert_eq!(dchisq(-1.0, 3.0, false).unwrap(), 0.0);
        assert!((dchisq(300.0, 300.0, false).unwrap() - 0.016_277_704_728_418_278).abs() < 1e-14);
        assert!((dchisq(5.0, 2.0, true).unwrap() + 3.193_147_180_559_945_4).abs() < 1e-15);
    }
}

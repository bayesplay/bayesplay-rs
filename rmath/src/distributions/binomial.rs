use crate::distributions::beta::{ln_beta_accurate, ln_beta_tails};
use crate::error::{Distribution, Error, Result, require};

fn binomial(size: f64, prob: f64) -> Result<statrs::distribution::Binomial> {
    // `as u64` would silently truncate (or saturate) a non-integer or negative size.
    require(
        size >= 0.0 && size.fract() == 0.0 && size <= u64::MAX as f64,
        Distribution::Binomial,
        "size",
        size,
        "must be a non-negative whole number",
    )?;
    require(
        (0.0..=1.0).contains(&prob),
        Distribution::Binomial,
        "prob",
        prob,
        "must be between 0 and 1",
    )?;
    statrs::distribution::Binomial::new(prob, size as u64).map_err(|_| Error::InvalidParameter {
        distribution: Distribution::Binomial,
        parameter: "prob".into(),
        value: prob,
        requirement: "rejected by statrs".into(),
    })
}

/// Binomial probability mass. As in R, the mass is 0 at any `x` that is not a
/// whole number in `0..=size`.
///
/// `ln C(n, k) = -ln(n + 1) - ln B(k + 1, n - k + 1)`, with the beta function
/// from `ln_beta_accurate`: statrs' `ln_pmf`, used here before, differenced
/// log-gammas of ~1e6 at n = 1e5 and was off by 1.3e-10.
pub fn dbinom(x: f64, size: f64, prob: f64, log: bool) -> Result<f64> {
    binomial(size, prob)?;
    if !(0.0..=size).contains(&x) || x.fract() != 0.0 {
        return Ok(if log { f64::NEG_INFINITY } else { 0.0 });
    }
    let (k, n) = (x, size);
    let ln_mass = if prob == 0.0 {
        if k == 0.0 { 0.0 } else { f64::NEG_INFINITY }
    } else if prob == 1.0 {
        if k == n { 0.0 } else { f64::NEG_INFINITY }
    } else {
        -(n + 1.0).ln() - ln_beta_accurate(k + 1.0, n - k + 1.0)
            + k * prob.ln()
            + (n - k) * (-prob).ln_1p()
    };
    Ok(if log { ln_mass } else { ln_mass.exp() })
}

/// Binomial distribution function, from `P(X <= k) = I_{1-p}(n - k, k + 1)`
pub fn pbinom(x: f64, size: f64, prob: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    binomial(size, prob)?;
    let (ln_lower, ln_upper) = if x.is_nan() {
        (f64::NAN, f64::NAN)
    } else if x < 0.0 {
        (f64::NEG_INFINITY, 0.0)
    } else if x >= size {
        (0.0, f64::NEG_INFINITY)
    } else {
        let k = x.floor();
        ln_beta_tails(size - k, k + 1.0, 1.0 - prob, prob)
    };
    let ln_p = if lower_tail { ln_lower } else { ln_upper };
    Ok(if log_p { ln_p } else { ln_p.exp() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_is_zero_off_the_integer_support() {
        let at_two = dbinom(2.0, 10.0, 0.3, false).unwrap();
        assert!((at_two - 0.233_474_440_5).abs() < 1e-9);
        for x in [2.7, -1.0, 11.0, f64::NAN] {
            assert_eq!(dbinom(x, 10.0, 0.3, false).unwrap(), 0.0);
            assert_eq!(dbinom(x, 10.0, 0.3, true).unwrap(), f64::NEG_INFINITY);
        }
    }

    #[test]
    fn invalid_sizes_are_errors() {
        for size in [-1.0, 10.5, f64::NAN, f64::INFINITY] {
            assert!(dbinom(1.0, size, 0.3, false).is_err());
            assert!(pbinom(1.0, size, 0.3, true, false).is_err());
        }
    }

    #[test]
    fn cdf_steps_at_integers_and_tails_complement() {
        assert_eq!(
            pbinom(2.5, 10.0, 0.3, true, false),
            pbinom(2.0, 10.0, 0.3, true, false)
        );
        assert_eq!(pbinom(-0.5, 10.0, 0.3, true, false).unwrap(), 0.0);
        assert_eq!(pbinom(10.0, 10.0, 0.3, true, false).unwrap(), 1.0);
        let lower = pbinom(3.0, 10.0, 0.3, true, false).unwrap();
        let upper = pbinom(3.0, 10.0, 0.3, false, false).unwrap();
        assert!((lower + upper - 1.0).abs() < 1e-15);
    }
}

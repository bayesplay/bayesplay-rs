use crate::error::{Distribution, Error, Result, require_not_nan, require_positive};
use statrs::distribution::Cauchy;

fn cauchy(location: f64, scale: f64) -> Result<Cauchy> {
    require_not_nan(Distribution::Cauchy, "location", location)?;
    require_positive(Distribution::Cauchy, "scale", scale)?;
    Cauchy::new(location, scale).map_err(|_| Error::InvalidParameter {
        distribution: Distribution::Cauchy,
        parameter: "scale".into(),
        value: scale,
        requirement: "rejected by statrs".into(),
    })
}

/// Cauchy density, `1 / (pi s (1 + z^2))` with `z = (x - location) / s`.
pub fn dcauchy(x: f64, location: f64, scale: f64, log: bool) -> Result<f64> {
    cauchy(location, scale)?;
    let z = (x - location) / scale;
    let ln_one_plus_z2 = if z.abs() > 1e100 {
        2.0 * z.abs().ln() + (z * z).recip().ln_1p()
    } else {
        (z * z).ln_1p()
    };
    let ln_density = if z.is_nan() {
        f64::NAN
    } else {
        -(core::f64::consts::PI * scale).ln() - ln_one_plus_z2
    };
    Ok(if log { ln_density } else { ln_density.exp() })
}

pub fn pcauchy(q: f64, location: f64, scale: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    cauchy(location, scale)?;
    let x = q - location;
    // atan(scale / |x|) computes the small tail without subtracting from 1/2.
    let small_tail = scale.atan2(x.abs()) / core::f64::consts::PI;
    match (lower_tail == (x < 0.0), log_p) {
        (true, true) => Ok(small_tail.ln()),
        (true, false) => Ok(small_tail),
        (false, true) => Ok((-small_tail).ln_1p()),
        (false, false) => Ok(1.0 - small_tail),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_tails_and_truncation_mass() {
        let small = pcauchy(1e20, 0.0, 2.0, false, false).unwrap();
        let want = 2e-20 / core::f64::consts::PI;
        assert!((small / want - 1.0).abs() < 1e-14);
        assert_eq!(pcauchy(-1e20, 0.0, 2.0, true, false).unwrap(), small);
        assert_eq!(pcauchy(-1e20, 0.0, 2.0, true, true).unwrap(), small.ln());
        assert_eq!(pcauchy(1e20, 0.0, 2.0, false, true).unwrap(), small.ln());
        assert_eq!(
            pcauchy(1e20, 0.0, 2.0, true, true).unwrap(),
            (-small).ln_1p()
        );
        assert_eq!(
            pcauchy(-1e20, 0.0, 2.0, false, true).unwrap(),
            (-small).ln_1p()
        );
        let mass = small - pcauchy(2e20, 0.0, 2.0, false, false).unwrap();
        assert!((mass / (small / 2.0) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn center_and_endpoints() {
        for lower_tail in [false, true] {
            assert_eq!(pcauchy(3.0, 3.0, 2.0, lower_tail, false).unwrap(), 0.5);
            for q in [f64::NEG_INFINITY, f64::INFINITY] {
                let want: f64 = if lower_tail == (q > 0.0) { 1.0 } else { 0.0 };
                assert_eq!(pcauchy(q, 3.0, 2.0, lower_tail, false).unwrap(), want);
                assert_eq!(pcauchy(q, 3.0, 2.0, lower_tail, true).unwrap(), want.ln());
            }
        }
    }
}

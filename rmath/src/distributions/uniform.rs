use crate::error::{Distribution, Error, Result, require, require_finite};
use statrs::distribution::Continuous;

fn validate_uniform(min: f64, max: f64) -> Result<()> {
    require_finite(Distribution::Uniform, "min", min)?;
    require_finite(Distribution::Uniform, "max", max)?;
    require(
        max > min,
        Distribution::Uniform,
        "max",
        max,
        "must exceed min",
    )
}

/// Uniform distribution function. Each tail is computed directly,
/// `(x - min) / (max - min)` or `(max - x) / (max - min)`: the upper tail as
/// `1 - cdf`, used here before, lost ~1e-5 relative near `max`.
pub fn punif(x: f64, min: f64, max: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    validate_uniform(min, max)?;
    if x.is_nan() {
        return Ok(f64::NAN);
    }
    let distance = if lower_tail { x - min } else { max - x };
    let p = (distance / (max - min)).clamp(0.0, 1.0);
    Ok(if log_p { p.ln() } else { p })
}

pub fn dunif(x: f64, min: f64, max: f64, log: bool) -> Result<f64> {
    validate_uniform(min, max)?;
    let dist =
        statrs::distribution::Uniform::new(min, max).map_err(|_| Error::InvalidParameter {
            distribution: Distribution::Uniform,
            parameter: "max".into(),
            value: max,
            requirement: "rejected by statrs".into(),
        })?;

    match log {
        true => Ok(dist.ln_pdf(x)),
        false => Ok(dist.pdf(x)),
    }
}

//! One-sample variance Bayes factors checked against the bfvartest package
//!
//! `data/bfvartest_onesd_reference.csv` has bfvartest's `onesd_test` values
//! (see `validation/r/bfvartest_onesd.R` for how its parameters map onto ours) and an
//! mpmath reference for each (`validation/python/bfvartest_mpmath.py`). bfvartest
//! integrates with R's `integrate()`, which loses accuracy as the likelihood
//! narrows (0.16 at n = 1000, and -inf where the truth is +801.8), so
//! bayesplay is checked against the reference on every row, and against
//! bfvartest on the rows where bfvartest agrees with the reference: if the
//! models differed, those rows would show it.

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/bfvartest_onesd_reference.csv");

/// Absolute error in the log Bayes factor against the mpmath reference.
const LOG_BF_TOLERANCE: f64 = 1e-10;

/// bfvartest is compared only where it agrees with the reference to this
/// (absolute, log Bayes factor), i.e. where R's integrate() was accurate.
const BFVARTEST_ACCURATE: f64 = 1e-6;

/// A bfvartest interval for phi = popsd / sigma as a range for the variance
/// ratio r = 1 / phi^2.
fn ratio_range(phi_lo: f64, phi_hi: f64) -> (Option<f64>, Option<f64>) {
    let lower = (phi_hi.is_finite()).then(|| phi_hi.powi(-2));
    let upper = (phi_lo > 0.0).then(|| phi_lo.powi(-2));
    (lower, upper)
}

struct Row {
    line: String,
    log_bf: f64,
    bfvartest: f64,
    reference: f64,
}

fn rows() -> Vec<Row> {
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("n,ratio,u,alt_lo,alt_hi,null_lo,null_hi,log_bf,reference_log_bf")
    );
    lines
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let n = |i: usize| -> f64 {
                match f[i] {
                    "NA" => f64::NAN,
                    "Inf" => f64::INFINITY,
                    "-Inf" => f64::NEG_INFINITY,
                    v => v.parse().unwrap_or_else(|_| panic!("bad number {v:?}")),
                }
            };
            let (size, ratio, shape) = (n(0), n(1), n(2));
            let likelihood: Likelihood = VarianceRatioLikelihood::new(ratio, size - 1.0)
                .unwrap()
                .into();
            let alternative: Prior = BetaPrimePrior::new(shape, ratio_range(n(3), n(4)))
                .unwrap()
                .into();
            let null: Prior = if n(5).is_nan() {
                PointPrior::new(1.0).unwrap().into()
            } else {
                BetaPrimePrior::new(shape, ratio_range(n(5), n(6)))
                    .unwrap()
                    .into()
            };
            let log_bf = (likelihood * alternative).ln_integrate(None, None).unwrap()
                - (likelihood * null).ln_integrate(None, None).unwrap();
            Row {
                line: line.to_string(),
                log_bf,
                bfvartest: n(7),
                reference: n(8),
            }
        })
        .collect()
}

#[test]
fn log_bayes_factors_match_high_precision_reference() {
    let failures: Vec<String> = rows()
        .iter()
        .filter_map(|r| {
            let error = (r.log_bf - r.reference).abs();
            // Written so that a NaN fails.
            let ok = error <= LOG_BF_TOLERANCE * r.reference.abs().max(1.0);
            (!ok).then(|| format!("{}: {} (error {error:.2e})", r.line, r.log_bf))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn log_bayes_factors_match_bfvartest_where_it_is_accurate() {
    let rows = rows();
    let accurate: Vec<&Row> = rows
        .iter()
        .filter(|r| (r.bfvartest - r.reference).abs() <= BFVARTEST_ACCURATE)
        .collect();
    // Most rows: every hypothesis type, prior shape and sample size up to 30.
    assert!(
        accurate.len() >= 250,
        "only {} accurate bfvartest rows",
        accurate.len()
    );
    let failures: Vec<String> = accurate
        .iter()
        .filter(|r| (r.log_bf - r.bfvartest).abs() > 2.0 * BFVARTEST_ACCURATE)
        .map(|r| format!("{}: {}", r.line, r.log_bf))
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

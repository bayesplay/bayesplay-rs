//! Two-sample t-test Bayes factors for strongly unbalanced designs (3/40,
//! 5/200, 100/7, 12/1000), checked against BayesFactor's `ttest.tstat` and the
//! R bayesplay package. `bayesfactor_ttest.rs` covers nearly balanced designs;
//! this checks that `NoncentralD2Likelihood` combines n1 and n2 the same way
//! (n = n1 n2 / (n1 + n2), df = n1 + n2 - 2) when they differ a lot. See
//! `validation/r/unbalanced_ttest.R`.

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/unbalanced_ttest.csv");

/// Absolute error in the log Bayes factor. The two R packages agree with each
/// other to ~1e-10.
const LOG_BF_TOLERANCE: f64 = 1e-8;

#[test]
fn unbalanced_two_sample_bayes_factors_match_r() {
    let mut failures = Vec::new();
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("t,n1,n2,rscale,bayesfactor_logbf,bayesplay_logbf")
    );
    for line in lines {
        let f: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
        let (t, n1, n2, rscale) = (f[0], f[1], f[2], f[3]);
        let d = t / (n1 * n2 / (n1 + n2)).sqrt();
        let likelihood: Likelihood = NoncentralD2Likelihood::new(d, n1, n2).unwrap().into();
        let h1 = (likelihood * Prior::from(CauchyPrior::new(0.0, rscale, (None, None)).unwrap()))
            .ln_integrate(None, None)
            .unwrap();
        let h0 = (likelihood * Prior::from(PointPrior::new(0.0).unwrap()))
            .ln_integrate(None, None)
            .unwrap();
        let got = h1 - h0;
        for (source, want) in [("BayesFactor", f[4]), ("R bayesplay", f[5])] {
            let error = (got - want).abs();
            // Written so that a NaN fails.
            let ok = error <= LOG_BF_TOLERANCE;
            if !ok {
                failures.push(format!(
                    "{line} ({source}): {got} vs {want} (error {error:.2e})"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

//! Truncated priors' log densities checked against high-precision references.
//! A truncated prior's log density at x is ln f(x) - ln P(lower < X < upper),
//! so this tests the normalising constant (`truncated_ln_normalization` and
//! the log CDFs under it) end to end: intervals far into a tail, tiny
//! intervals, intervals at the support's ends, and large shapes.
//!
//! The references in `data/truncated_priors.csv` were computed with mpmath,
//! the mass both from the distribution function and by integration. See
//! `validation/python/truncated_priors_reference.py`.

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/truncated_priors.csv");

/// Error in the log density, relative to the larger of |ln f(x)| and
/// |ln mass| (the two terms subtracted) where that exceeds 1.
/// Measured worst: ~7e-14, for Beta(1e4, 1e4) on [0.45, 0.46]. Before
/// narrow intervals were integrated, N(0, 1) on [-1e-10, 1e-10] was off by
/// 6.7e-7; before dcauchy was fixed, a Cauchy prior on [1e300, inf) gave -inf.
const LN_DENSITY_TOLERANCE: f64 = 1e-12;

#[test]
fn truncated_log_densities_match_reference() {
    let mut failures = Vec::new();
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("family,p1,p2,p3,lower,upper,x,ln_density")
    );
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let n = |i: usize| -> f64 {
            f[i].parse()
                .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
        };
        let (p1, p2, p3, x, want, ln_mass) = (n(1), n(2), n(3), n(6), n(7), n(8));
        let bound = |v: f64| v.is_finite().then_some(v);
        let range = (bound(n(4)), bound(n(5)));
        let prior: Prior = match f[0] {
            "normal" => NormalPrior::new(p1, p2, range).unwrap().into(),
            "cauchy" => CauchyPrior::new(p1, p2, range).unwrap().into(),
            "student_t" => StudentTPrior::new(p1, p2, p3, range).unwrap().into(),
            "beta" => BetaPrior::new(p1, p2, range).unwrap().into(),
            "beta_prime" => BetaPrimePrior::new(p1, range).unwrap().into(),
            other => panic!("unknown prior {other}"),
        };
        let got = prior.ln_function(x);
        let error = got.as_ref().map(|g| (g - want).abs()).unwrap_or(f64::NAN);
        // Written so that a NaN (or an error) fails.
        let scale = (want + ln_mass).abs().max(ln_mass.abs()).max(1.0);
        let ok = error <= LN_DENSITY_TOLERANCE * scale;
        if !ok {
            failures.push(format!(
                "{}({p1}, {p2}, {p3}) on {range:?} at {x}: {got:?} vs {want} (error {error:.2e})",
                f[0]
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

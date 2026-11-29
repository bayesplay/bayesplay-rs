//! `Posterior` (densities and interval probabilities) and `Predictive`
//! checked against high-precision references, and the predictive checked to
//! be a proper density over its outcome.
//!
//! The references in `data/posterior_predictive.csv` were computed with mpmath
//! and, for normal x normal and binomial x beta, compared with the conjugate
//! closed forms. See `validation/python/posterior_predictive_reference.py`.

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/posterior_predictive.csv");

/// Error in the log value, relative to |ln v| where that exceeds 1. Measured
/// worst: 1.3e-12 (an interval under the binomial(99990, 100000) posterior);
/// most are ~1e-15.
const LN_TOLERANCE: f64 = 1e-11;

fn bound(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

fn model(f: &[&str]) -> Model {
    let n = |i: usize| -> f64 {
        f[i].parse()
            .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
    };
    let (l1, l2, l3) = (n(2), n(3), n(4));
    let likelihood: Likelihood = match f[1] {
        "normal" => NormalLikelihood::new(l1, l2).unwrap().into(),
        "student_t" => StudentTLikelihood::new(l1, l2, l3).unwrap().into(),
        "noncentral_t" => NoncentralTLikelihood::new(l1, l2).unwrap().into(),
        "noncentral_d" => NoncentralDLikelihood::new(l1, l2).unwrap().into(),
        "noncentral_d2" => NoncentralD2Likelihood::new(l1, l2, l3).unwrap().into(),
        "binomial" => BinomialLikelihood::new(l1, l2).unwrap().into(),
        "variance_ratio" => VarianceRatioLikelihood::new(l1, l2).unwrap().into(),
        other => panic!("unknown likelihood {other}"),
    };
    let (p1, p2, range) = (n(6), n(7), (bound(n(9)), bound(n(10))));
    let prior: Prior = match f[5] {
        "normal" => NormalPrior::new(p1, p2, range).unwrap().into(),
        "cauchy" => CauchyPrior::new(p1, p2, range).unwrap().into(),
        "beta" => BetaPrior::new(p1, p2, range).unwrap().into(),
        "beta_prime" => BetaPrimePrior::new(p1, range).unwrap().into(),
        other => panic!("unknown prior {other}"),
    };
    likelihood * prior
}

#[test]
fn posteriors_and_predictives_match_reference() {
    let mut failures = Vec::new();
    let mut lines = FIXTURE.lines();
    assert!(lines.next().expect("header").starts_with("kind,likelihood"));
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let n = |i: usize| -> f64 {
            f[i].parse()
                .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
        };
        let (a, b, want) = (n(11), n(12), n(13));
        let model = model(&f);
        let got = match f[0] {
            "posterior_density" => model.posterior().unwrap().ln_function(a).unwrap(),
            "posterior_interval" => model
                .posterior()
                .unwrap()
                .integrate(bound(a), bound(b))
                .unwrap()
                .ln(),
            "predictive" => model.predictive().function(a).unwrap().ln(),
            other => panic!("unknown kind {other}"),
        };
        let error = (got - want).abs();
        // Written so that a NaN fails.
        let ok = error <= LN_TOLERANCE * want.abs().max(1.0);
        if !ok {
            failures.push(format!("{line}: {got} (error {error:.2e})"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The predictive is a density over the outcome (for effect sizes, over d:
/// the likelihood is a t density in t = d sqrt(n), and the predictive carries
/// the Jacobian sqrt(n)). R's bayesplay returns the marginal itself, which
/// integrates to 1 / sqrt(n) over d.
#[test]
fn continuous_predictives_integrate_to_one() {
    let cases: Vec<(Model, f64, f64)> = vec![
        (
            Likelihood::from(NoncentralDLikelihood::new(0.4, 20.0).unwrap())
                * Prior::from(NormalPrior::new(0.0, 1.0, (Some(0.0), None)).unwrap()),
            f64::NEG_INFINITY,
            f64::INFINITY,
        ),
        (
            Likelihood::from(NoncentralD2Likelihood::new(0.5, 20.0, 25.0).unwrap())
                * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap()),
            f64::NEG_INFINITY,
            f64::INFINITY,
        ),
        (
            Likelihood::from(NoncentralTLikelihood::new(2.5, 20.0).unwrap())
                * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap()),
            f64::NEG_INFINITY,
            f64::INFINITY,
        ),
        (
            Likelihood::from(NormalLikelihood::new(0.5, 0.2).unwrap())
                * Prior::from(CauchyPrior::new(0.0, 0.707, (None, None)).unwrap()),
            f64::NEG_INFINITY,
            f64::INFINITY,
        ),
        (
            Likelihood::from(VarianceRatioLikelihood::new(1.6, 9.0).unwrap())
                * Prior::from(BetaPrimePrior::new(2.16, (None, None)).unwrap()),
            0.0,
            f64::INFINITY,
        ),
    ];
    for (model, lower, upper) in cases {
        let predictive = model.predictive();
        let total = rmath::Quadrature {
            lower,
            upper,
            rel_tol: 1e-9,
            ..Default::default()
        }
        .integrate(|x| predictive.function(x).unwrap())
        .unwrap()
        .value;
        assert!(
            (total - 1.0).abs() < 1e-7,
            "{model:?}: predictive integrates to {total}"
        );
    }
}

#[test]
fn binomial_predictive_sums_to_one() {
    let model = Likelihood::from(BinomialLikelihood::new(3.0, 10.0).unwrap())
        * Prior::from(BetaPrior::new(2.0, 3.0, (None, None)).unwrap());
    let predictive = model.predictive();
    let total: f64 = (0..=10)
        .map(|k| predictive.function(k as f64).unwrap())
        .sum();
    assert!((total - 1.0).abs() < 1e-12, "sums to {total}");
}

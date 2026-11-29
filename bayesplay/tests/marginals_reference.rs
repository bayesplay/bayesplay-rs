//! `Model::ln_integrate` (the log marginal likelihood) checked against
//! high-precision references for every likelihood family x prior family,
//! including truncated priors, likelihoods far from the prior, very narrow
//! and very wide likelihoods, and point priors.
//!
//! The references in `data/marginals.csv` were computed with mpmath, each by
//! two methods (a direct integral checked under refinement, and a closed form
//! or an independent integral representation where one exists), and compared
//! with the R bayesplay package. See `validation/python/marginals_reference.py`.

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/marginals.csv");

/// Error in the log marginal (relative to |ln m| where that exceeds 1), i.e.
/// roughly the relative error in the marginal. Measured worst: 4.7e-12, for
/// binomial(99990, 100000) x beta(0.5, 0.5).
const LN_MARGINAL_TOLERANCE: f64 = 5e-11;

struct Case {
    likelihood: Likelihood,
    prior: Prior,
    name: String,
    ln_marginal: f64,
}

fn range(lower: f64, upper: f64) -> (Option<f64>, Option<f64>) {
    let bound = |x: f64| x.is_finite().then_some(x);
    (bound(lower), bound(upper))
}

fn cases() -> Vec<Case> {
    let mut lines = FIXTURE.lines();
    let header = lines.next().expect("fixture has a header");
    assert!(header.starts_with("likelihood,l1,l2,l3,prior,p1,p2,p3,lower,upper,ln_marginal"));
    lines
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let n = |i: usize| -> f64 {
                f[i].parse()
                    .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
            };
            let (l1, l2, l3) = (n(1), n(2), n(3));
            let likelihood: Likelihood = match f[0] {
                "normal" => NormalLikelihood::new(l1, l2).unwrap().into(),
                "student_t" => StudentTLikelihood::new(l1, l2, l3).unwrap().into(),
                "noncentral_t" => NoncentralTLikelihood::new(l1, l2).unwrap().into(),
                "noncentral_d" => NoncentralDLikelihood::new(l1, l2).unwrap().into(),
                "noncentral_d2" => NoncentralD2Likelihood::new(l1, l2, l3).unwrap().into(),
                "binomial" => BinomialLikelihood::new(l1, l2).unwrap().into(),
                "variance_ratio" => VarianceRatioLikelihood::new(l1, l2).unwrap().into(),
                other => panic!("unknown likelihood {other}"),
            };
            let (p1, p2, p3, r) = (n(5), n(6), n(7), range(n(8), n(9)));
            let prior: Prior = match f[4] {
                "normal" => NormalPrior::new(p1, p2, r).unwrap().into(),
                "cauchy" => CauchyPrior::new(p1, p2, r).unwrap().into(),
                "student_t" => StudentTPrior::new(p1, p2, p3, r).unwrap().into(),
                "uniform" => UniformPrior::new(p1, p2).unwrap().into(),
                "point" => PointPrior::new(p1).unwrap().into(),
                "beta" => BetaPrior::new(p1, p2, r).unwrap().into(),
                "beta_prime" => BetaPrimePrior::new(p1, r).unwrap().into(),
                other => panic!("unknown prior {other}"),
            };
            Case {
                likelihood,
                prior,
                name: format!(
                    "{}({}, {}, {}) x {}({}, {}, {}, {:?})",
                    f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], r
                ),
                ln_marginal: n(10),
            }
        })
        .collect()
}

#[test]
fn fixture_covers_every_family() {
    let cases = cases();
    for family in [
        "normal(",
        "student_t(",
        "noncentral_t(",
        "noncentral_d(",
        "noncentral_d2(",
        "binomial(",
        "variance_ratio(",
    ] {
        assert!(
            cases.iter().any(|c| c.name.starts_with(family)),
            "no {family} likelihood"
        );
    }
    for family in [
        "x normal(",
        "x cauchy(",
        "x student_t(",
        "x uniform(",
        "x point(",
        "x beta(",
        "x beta_prime(",
    ] {
        assert!(
            cases.iter().any(|c| c.name.contains(family)),
            "no {family} prior"
        );
    }
}

#[test]
fn ln_marginals_match_reference() {
    let failures: Vec<String> = cases()
        .iter()
        .filter_map(|c| {
            let got = (c.likelihood * c.prior).ln_integrate(None, None);
            let error = got
                .as_ref()
                .map(|g| (g - c.ln_marginal).abs())
                .unwrap_or(f64::NAN);
            // Written so that a NaN (or an error) fails.
            let ok = error <= LN_MARGINAL_TOLERANCE * c.ln_marginal.abs().max(1.0);
            (!ok).then(|| {
                format!(
                    "{}: {got:?} vs {} (error {error:.2e})",
                    c.name, c.ln_marginal
                )
            })
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

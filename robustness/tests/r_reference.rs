//! The examples from the R package's robustness vignette
//! (https://bayesplay.github.io/bayesplay/articles/robustness.html).
//!
//! The Bayes factors are from `bfrr()` in bayesplay 0.9.4, printed to 15
//! significant figures. The R package is the gold standard: if a test fails,
//! the engine needs fixing, not the expectation.
//!
//! `bfrr()` and this crate differ in which values they test, and the app's
//! tests (`bayesplay-web/tests/robustness.test.tsx`) are the reference for
//! that. Given a range and `steps`, both divide the range into `steps` equal
//! steps. R then drops the last value, so it tests `steps` values and never
//! the upper end of the range, and it drops any `sd`, `scale` or `df` at or
//! below zero. This crate tests all `steps + 1` values, adds the model's own
//! value, and reports a value that makes no prior as `None`.

use approx::assert_relative_eq;
use bayesplay::prelude::*;
use robustness::{Comparison, Cutoff, ParamRange, PriorParam, Support, grid, sweep};

/// How closely the engine's Bayes factors match R's.
const TOLERANCE: f64 = 1e-6;

fn count(support: &[Option<Support>], wanted: Option<Support>) -> usize {
    support.iter().filter(|s| **s == wanted).count()
}

/// The index of a tested value, allowing for the last bit of rounding: R's
/// `seq()` and the app's spacing don't always land on the same double.
fn position(values: &[f64], value: f64) -> usize {
    values
        .iter()
        .position(|v| (v - value).abs() < 1e-12)
        .unwrap_or_else(|| panic!("{value} was not tested"))
}

fn student_t_example() -> Comparison {
    // data_model <- likelihood(family = "student_t", mean = 5, sd = 11, df = 12)
    // alternative_prior <- prior(family = "normal", mean = 0, sd = 15)
    // null_prior <- prior(family = "point", point = 0)
    Comparison {
        likelihood: StudentTLikelihood::new(5.0, 11.0, 12.0).unwrap().into(),
        alternative: NormalPrior::new(0.0, 15.0, (None, None)).unwrap().into(),
        null: PointPrior::new(0.0).unwrap().into(),
    }
}

fn noncentral_d_example() -> Comparison {
    // data_model <- likelihood(family = "noncentral_d", d = 0.2, n = 50)
    // alternative_prior <- prior(family = "cauchy", location = 0, scale = 1)
    // null_prior <- prior(family = "point", point = 0)
    Comparison {
        likelihood: NoncentralDLikelihood::new(0.2, 50.0).unwrap().into(),
        alternative: CauchyPrior::new(0.0, 1.0, (None, None)).unwrap().into(),
        null: PointPrior::new(0.0).unwrap().into(),
    }
}

#[test]
fn normal_sd_sweep_matches_bfrr() {
    // rr <- bfrr(data_model, alternative_prior, null_prior, parameters = list(sd = c(1, 50)))
    let result = sweep(
        &student_t_example(),
        &ParamRange::new(PriorParam::Sd, 1.0, 50.0, 100),
    )
    .unwrap();

    // rr$data[, c("sd", "bf")], every tenth row and the last.
    let r = [
        (1.0, 0.996731738812687),
        (9.33, 0.797659582745784),
        (13.74, 0.669401178259665),
        (18.15, 0.564700696459048),
        (22.56, 0.483129151865983),
        (26.97, 0.419691079366447),
        (31.38, 0.369719566945325),
        (35.79, 0.329691436837313),
        (40.2, 0.297083290489753),
        (44.61, 0.270100794729458),
        (49.02, 0.247456702629315),
    ];
    for (sd, bf) in r {
        let at = position(result.values(), sd);
        assert_relative_eq!(result.bf10()[at].unwrap(), bf, max_relative = TOLERANCE);
    }

    // integral(data_model * alternative_prior) / integral(data_model * null_prior)
    let own = result.original().unwrap();
    assert_eq!(result.values()[own], 15.0);
    assert_relative_eq!(
        result.bf10()[own].unwrap(),
        0.63691317774488,
        max_relative = TOLERANCE
    );

    // R tests 100 values: 71 inconclusive, 29 for H0. This crate adds the
    // model's own sd of 15 (inconclusive) and the upper end, 50 (for H0).
    let cutoff = Cutoff::default();
    let support = result.support(cutoff);
    assert_eq!(result.values().len(), 102);
    assert_eq!(count(&support, Some(Support::Inconclusive)), 71 + 1);
    assert_eq!(count(&support, Some(Support::H0)), 29 + 1);
    assert_eq!(count(&support, Some(Support::H1)), 0);
    assert_eq!(count(&support, None), 0);

    // In R the inconclusive values run from 1 to 35.3.
    let regions = result.regions(cutoff);
    assert_eq!(
        regions.iter().map(|r| r.support).collect::<Vec<_>>(),
        [Some(Support::Inconclusive), Some(Support::H0)]
    );
    let (lower, upper) = result.robust_range(cutoff).unwrap();
    assert_eq!(lower, 1.0);
    assert_relative_eq!(upper, 35.3, epsilon = 1e-9);
}

#[test]
fn cauchy_scale_sweep_matches_bfrr() {
    // rr <- bfrr(data_model, alternative_prior, null_prior, parameters = list(scale = c(0.1, 2)))
    let result = sweep(
        &noncentral_d_example(),
        &ParamRange::new(PriorParam::Scale, 0.1, 2.0, 100),
    )
    .unwrap();

    let r = [
        (0.1, 0.961322479572432),
        (0.423, 0.571964039670369),
        (0.594, 0.449392388117399),
        (0.765, 0.366400350240481),
        (0.936, 0.307773217929281),
        (1.107, 0.26462336100743),
        (1.278, 0.231732852666711),
        (1.449, 0.20592278727217),
        (1.62, 0.185175007166762),
        (1.791, 0.168157958733805),
        (1.962, 0.153962490894438),
    ];
    for (scale, bf) in r {
        let at = position(result.values(), scale);
        assert_relative_eq!(result.bf10()[at].unwrap(), bf, max_relative = TOLERANCE);
    }

    let own = result.original().unwrap();
    assert_eq!(result.values()[own], 1.0);
    assert_relative_eq!(
        result.bf10()[own].unwrap(),
        0.290149792572652,
        max_relative = TOLERANCE
    );

    // R tests 100 values: 40 inconclusive, 60 for H0. This crate adds the
    // model's own scale of 1 and the upper end, 2, both for H0.
    let support = result.support(Cutoff::default());
    assert_eq!(result.values().len(), 102);
    assert_eq!(count(&support, Some(Support::Inconclusive)), 40);
    assert_eq!(count(&support, Some(Support::H0)), 60 + 2);
}

#[test]
fn cauchy_scale_and_location_grid_matches_bfrr() {
    // rr <- bfrr(data_model, alternative_prior, null_prior,
    //   parameters = list(scale = c(0, 2), location = c(-1, 1)), steps = 32)
    let result = grid(
        &noncentral_d_example(),
        &ParamRange::new(PriorParam::Scale, 0.0, 2.0, 32),
        &ParamRange::new(PriorParam::Location, -1.0, 1.0, 32),
    )
    .unwrap();

    // rr$data[, c("scale", "location", "bf")]
    let r = [
        (0.0625, -1.0, 0.0138584954057776),
        (0.5, -0.8125, 0.124497442864893),
        (0.875, 0.0, 0.326550459993666),
        (0.125, 0.375, 1.04313567269099),
        (0.4375, 0.9375, 0.193129190744307),
    ];
    for (scale, location, bf) in r {
        let i = position(&result.x, scale);
        let j = position(&result.y, location);
        assert_relative_eq!(result.at(i, j).unwrap(), bf, max_relative = TOLERANCE);
    }

    // R drops the scale of 0, and then has its 32 scales without dropping the
    // upper end; it does drop the upper end of the locations. That leaves
    // 32 x 32 priors, 844 for H0 and 180 inconclusive. The same priors here
    // are the grid without its first column and its last row.
    let support = result.support(Cutoff::default());
    let shared: Vec<_> = (0..32)
        .flat_map(|j| (1..=32).map(move |i| (i, j)))
        .map(|(i, j)| support[j * 33 + i])
        .collect();
    assert_eq!(shared.len(), 1024);
    assert_eq!(count(&shared, Some(Support::H0)), 844);
    assert_eq!(count(&shared, Some(Support::Inconclusive)), 180);

    // A scale of zero is no prior, so the first column has no Bayes factors.
    assert!((0..33).all(|j| result.at(0, j).is_none()));
    assert_eq!(count(&support, None), 33);
}

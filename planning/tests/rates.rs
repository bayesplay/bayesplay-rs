use bayesplay::prelude::*;
use planning::{PlannedRates, PlannedStudy, PlanningError, conclusions, planned_rates};

fn point(x: f64) -> Prior {
    PointPrior::new(x).unwrap().into()
}
fn normal(se: f64) -> Likelihood {
    NormalLikelihood::new(0.0, se).unwrap().into()
}
fn study(likelihoods: Vec<Likelihood>) -> PlannedStudy {
    PlannedStudy {
        likelihoods,
        alt: point(0.5),
        nul: point(0.0),
        effect: 0.5,
        cutoff: 3.0,
    }
}

fn check(rates: PlannedRates, h0: f64, h1: f64) {
    assert!((rates.h0 - h0).abs() < 1e-9);
    assert!((rates.h1 - h1).abs() < 1e-9);
    assert!((rates.inconclusive - (1.0 - h0 - h1)).abs() < 1e-9);
}

#[test]
fn fixed_normal_effects_in_batch_order() {
    let errors = [0.2, 0.1, 0.3, 0.2];
    let mut study = study(errors.map(normal).to_vec());
    for effect in [0.0, 0.5] {
        study.effect = effect;
        let rates = planned_rates(&study).unwrap();
        assert_eq!(rates.len(), errors.len());
        for (rate, se) in rates.into_iter().zip(errors) {
            let width = se * se * study.cutoff.ln() / 0.5;
            let h0 = rmath::pnorm(0.25 - width, effect, se, true, false).unwrap();
            let h1 = rmath::pnorm(0.25 + width, effect, se, false, false).unwrap();
            check(rate.unwrap(), h0, h1);
        }
    }
}

#[test]
fn two_sided_alternative_adds_both_tails() {
    // H1 predicts N(0,2²) and H0 predicts N(0,1). BF10 = exp(3x²/8)/2.
    let mut study = study(vec![normal(1.0)]);
    study.alt = NormalPrior::new(0.0, 3.0_f64.sqrt(), (None, None))
        .unwrap()
        .into();
    study.effect = 0.0;
    study.cutoff = 1.5;
    let radius = |bf: f64| ((2.0 * bf).ln() * 8.0 / 3.0).sqrt();
    let tail = |bf| rmath::pnorm(radius(bf), 0.0, 1.0, false, false).unwrap();
    check(
        planned_rates(&study).unwrap()[0].unwrap(),
        1.0 - 2.0 * tail(1.0 / study.cutoff),
        2.0 * tail(study.cutoff),
    );
}

#[test]
fn effect_size_rates_match_sampling_tails() {
    let study = study(vec![
        NoncentralDLikelihood::new(0.0, 40.0).unwrap().into(),
        NoncentralD2Likelihood::new(0.0, 20.0, 30.0).unwrap().into(),
    ]);
    let regions = conclusions(&study).unwrap();
    let rates = planned_rates(&study).unwrap();
    for ((region, rate), (n_eff, df)) in regions
        .into_iter()
        .zip(rates)
        .zip([(40_f64, 39.0), (12.0, 48.0)])
    {
        let region = region.unwrap();
        assert_eq!(
            region.supports(),
            [
                planning::Support::H0,
                planning::Support::Inconclusive,
                planning::Support::H1
            ]
        );
        let scale = n_eff.sqrt();
        let tail =
            |x, lower| rmath::pnt(x * scale, df, study.effect * scale, lower, false).unwrap();
        check(
            rate.unwrap(),
            tail(region.boundaries()[0], true),
            tail(region.boundaries()[1], false),
        );
    }
}

#[test]
fn constant_and_unresolved_designs_and_invalid_input() {
    let mut study = study(vec![normal(1.0), normal(1e-30)]);
    study.nul = study.alt;
    let rates = planned_rates(&study).unwrap();
    check(rates[0].unwrap(), 0.0, 0.0);
    // The second design's search window collapses at floating-point precision.
    assert_eq!(rates[1], None);
    study
        .likelihoods
        .push(BinomialLikelihood::new(0.0, 30.0).unwrap().into());
    assert!(matches!(
        planned_rates(&study),
        Err(PlanningError::InvalidDesign { index: 2, .. })
    ));
}

#[test]
fn randomized_normal_point_hypotheses_match_analytic_rates() {
    // Reproducible property sweep. Vary scale logarithmically, reverse
    // hypotheses, and include cutoffs at or close to the tie.
    let mut rng = planning::Rng::new(275014);
    for case in 0..256 {
        let se = 10_f64.powf(-2.0 + 3.0 * rng.uniform());
        let midpoint = 4.0 * rng.normal();
        let separation = se * 10_f64.powf(-1.0 + 2.0 * rng.uniform());
        let sign = if case % 2 == 0 { 1.0 } else { -1.0 };
        let h1 = midpoint + sign * separation / 2.0;
        let h0 = midpoint - sign * separation / 2.0;
        let mut study = study(vec![normal(se)]);
        study.alt = point(h1);
        study.nul = point(h0);
        study.effect = midpoint + se * (10.0 * rng.uniform() - 5.0);
        study.cutoff = match case % 4 {
            0 => 1.0,
            1 => 1.00001,
            _ => (5.0 * rng.uniform()).exp(),
        };
        let width = se * se * study.cutoff.ln() / (h1 - h0).abs();
        let left = rmath::pnorm(midpoint - width, study.effect, se, true, false).unwrap();
        let right = rmath::pnorm(midpoint + width, study.effect, se, false, false).unwrap();
        let (h0_rate, h1_rate) = if sign > 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        let expected = [h0_rate, 1.0 - left - right, h1_rate];
        let rates = planned_rates(&study).unwrap()[0]
            .unwrap_or_else(|| panic!("unresolved case {case}: {study:?}"));
        for (actual, reference) in [rates.h0, rates.inconclusive, rates.h1]
            .into_iter()
            .zip(expected)
        {
            // The window can omit up to 0.0001 total generating probability.
            assert!(
                (actual - reference).abs() <= 0.0001 + 1e-9,
                "case {case}: {study:?}, planned {actual}, analytic {reference}"
            );
        }
    }
}

#[test]
fn analytic_narrow_central_region_and_two_decisive_tails() {
    let design = normal(0.2);
    let mut study = study(vec![design]);
    let centre = -0.37;
    let se = 0.2;
    study.nul = point(centre);
    study.alt = NormalPrior::new(centre, 3.0_f64.sqrt() * se, (None, None))
        .unwrap()
        .into();
    study.effect = centre;
    // The minimum BF is 1/2. A cutoff just below 2 leaves a narrow H0 interval.
    study.cutoff = 1.9997;
    let rates = planned_rates(&study).unwrap()[0].unwrap();
    let radius = |bf: f64| (8.0 * (2.0 * bf).ln() / 3.0).sqrt();
    let phi = |z, lower| rmath::pnorm(z, 0.0, 1.0, lower, false).unwrap();
    check(
        rates,
        2.0 * phi(radius(study.cutoff.recip()), true) - 1.0,
        2.0 * phi(radius(study.cutoff), false),
    );
}

#[path = "rates/full_study_simulations.rs"]
mod full_study_simulations;

#[test]
fn narrow_uniform_peak_matches_closed_form_rates() {
    let se = 80_f64.sqrt().recip();
    let centre = 0.3;
    let mut study = study(vec![normal(se)]);
    study.alt = UniformPrior::new(-0.1, 0.7).unwrap().into();
    study.nul = UniformPrior::new(-15., 16.).unwrap().into();
    study.effect = centre;
    let bf = |x: f64| {
        let marginal = |a: f64, b: f64| {
            let lower = x >= a.midpoint(b);
            let cdf = |z| rmath::pnorm(z, x, se, lower, false).unwrap();
            (cdf(b) - cdf(a)).abs() / (b - a)
        };
        marginal(-0.1, 0.7) / marginal(-15., 16.)
    };
    for multiplier in [0.99999, 1.00001] {
        study.cutoff = multiplier * bf(centre);
        // Bisect each side independently using the closed-form marginal.
        let edge = |mut inside: f64, mut outside: f64, threshold: f64| {
            assert!(bf(inside) > threshold && bf(outside) < threshold);
            for _ in 0..60 {
                let x = inside.midpoint(outside);
                if bf(x) > threshold {
                    inside = x;
                } else {
                    outside = x;
                }
            }
            inside.midpoint(outside)
        };
        let prob = |x, lower| rmath::pnorm(x, centre, se, lower, false).unwrap();
        let h0 = prob(edge(centre, -2., 1. / study.cutoff), true)
            + prob(edge(centre, 2., 1. / study.cutoff), false);
        let h1 = if multiplier < 1. {
            prob(edge(centre, 0.4, study.cutoff), true)
                - prob(edge(centre, 0.2, study.cutoff), true)
        } else {
            0.
        };
        let rates = planned_rates(&study).unwrap()[0].unwrap();
        // Compare absolute probabilities to 1e-9, including the empty H1 region.
        check(rates, h0, h1);
        let regions = conclusions(&study).unwrap().pop().unwrap().unwrap();
        for x in [0.2, centre, 0.4] {
            assert_eq!(regions.at(x), planning::Support::of(bf(x), study.cutoff));
        }
    }
}

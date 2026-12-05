use super::*;

// Draw each participant from N(effect, 1) and accumulate the sample mean
// and within-group sum of squares. The planner never sees these raw draws.
fn simulate_group(rng: &mut planning::Rng, n: usize, effect: f64) -> (f64, f64) {
    let mut mean = 0.0;
    let mut squares = 0.0;
    for i in 1..=n {
        let x = effect + rng.normal();
        let delta = x - mean;
        mean += delta / i as f64;
        squares += delta * (x - mean);
    }
    (mean, squares)
}

#[test]
fn rates_match_full_study_simulations() {
    const STUDIES: usize = 1_120_000;
    let mut study = study(vec![
        normal(0.2), // known population SD of 1 and 25 participants
        NoncentralDLikelihood::new(0.0, 25.0).unwrap().into(),
        NoncentralD2Likelihood::new(0.0, 20.0, 30.0).unwrap().into(),
    ]);
    let mut rng = planning::Rng::new(20261205);
    for effect in [0.0, 0.5, 0.25, -0.25] {
        study.effect = effect;
        let expected = planned_rates(&study).unwrap();
        for (&design, rates) in study.likelihoods.iter().zip(expected) {
            let alt = (design * study.alt).predictive();
            let nul = (design * study.nul).predictive();
            compare_simulation(
                &study,
                design,
                rates.unwrap(),
                STUDIES,
                &mut rng,
                |observed| alt.log_predictive_ratio(&nul, observed).unwrap(),
            );
        }
    }
}

// Normal-mean fixtures use a known population SD of 1, so SE = 1 / sqrt(n).
fn simulate_observation(design: Likelihood, effect: f64, rng: &mut planning::Rng) -> f64 {
    match design {
        Likelihood::Normal(l) => {
            let n = l.se.recip().powi(2).round() as usize;
            assert_eq!(l.se, 1.0 / (n as f64).sqrt());
            simulate_group(rng, n, effect).0
        }
        Likelihood::NoncentralD(d) => {
            let (mean, squares) = simulate_group(rng, d.n as usize, effect);
            mean / (squares / (d.n - 1.0)).sqrt()
        }
        Likelihood::NoncentralD2(d) => {
            let (first, ss1) = simulate_group(rng, d.n1 as usize, effect);
            let (second, ss2) = simulate_group(rng, d.n2 as usize, 0.0);
            let pooled_sd = ((ss1 + ss2) / (d.n1 + d.n2 - 2.0)).sqrt();
            (first - second) / pooled_sd
        }
        _ => unreachable!(),
    }
}

fn compare_simulation(
    study: &PlannedStudy,
    design: Likelihood,
    rates: PlannedRates,
    simulations: usize,
    rng: &mut planning::Rng,
    log_bf: impl Fn(f64) -> f64,
) {
    let mut counts = [0usize; 3];
    for _ in 0..simulations {
        let observed = simulate_observation(design, study.effect, rng);
        let score = log_bf(observed);
        assert!(score.is_finite(), "{study:?}, observation {observed}");
        if score >= study.cutoff.ln() {
            counts[2] += 1;
        } else if score <= -study.cutoff.ln() {
            counts[0] += 1;
        } else {
            counts[1] += 1;
        }
    }
    for (p, count) in [rates.h0, rates.inconclusive, rates.h1]
        .into_iter()
        .zip(counts)
    {
        let n = simulations as f64;
        // Two tails per outcome. Bonferroni gives the 25 scenarios × 3
        // outcomes a combined false-rejection probability of at most 1%.
        let min_tail = 0.01 / (2.0 * 25.0 * 3.0);
        let k = count as f64;
        let lower = rmath::pbinom(k, n, p, true, false).unwrap();
        let upper = rmath::pbinom(k - 1.0, n, p, false, false).unwrap();
        assert!(
            lower.min(upper) >= min_tail,
            "{study:?}, {design:?}: observed {count}/{simulations}, expected {p}, tails {lower}, {upper}"
        );
    }
}

#[test]
fn simulations_with_interval_alternative_and_point_null() {
    // Integrating a normal likelihood over a uniform [a,b] prior gives
    // (Phi((b-x)/se) - Phi((a-x)/se)) / (b-a), an independent BF oracle.
    let design = normal(0.2);
    let mut study = study(vec![design]);
    let (a, b) = (0.35, 0.42);
    study.alt = UniformPrior::new(a, b).unwrap().into();
    let mut rng = planning::Rng::new(423991);
    for (effect, cutoff) in [(-0.4, 3.0), (0.2, 1.0), (0.5, 10.0)] {
        study.effect = effect;
        study.cutoff = cutoff;
        let rates = planned_rates(&study).unwrap()[0].unwrap();
        compare_simulation(&study, design, rates, 1_120_000, &mut rng, |x| {
            let lower = x >= a.midpoint(b);
            let tail = |bound| rmath::pnorm(bound, x, 0.2, lower, false).unwrap();
            let marginal = (tail(b) - tail(a)).abs() / (b - a);
            marginal.ln() - rmath::dnorm(x, 0.0, 0.2, true).unwrap()
        });
    }
}

#[test]
fn small_and_unbalanced_effect_size_studies() {
    let mut rng = planning::Rng::new(93581);
    let designs = [
        NoncentralDLikelihood::new(0.0, 4.0).unwrap().into(),
        NoncentralD2Likelihood::new(0.0, 3.0, 41.0).unwrap().into(),
    ];
    let mut study = study(designs.to_vec());
    study.alt = point(-0.8);
    for (effect, cutoff) in [(-0.4, 1.0), (0.25, 3.0), (-0.8, 30.0)] {
        study.cutoff = cutoff;
        study.effect = effect;
        for (design, rate) in designs.into_iter().zip(planned_rates(&study).unwrap()) {
            let alt = (design * study.alt).predictive();
            let nul = (design * study.nul).predictive();
            compare_simulation(&study, design, rate.unwrap(), 560_000, &mut rng, |x| {
                alt.log_predictive_ratio(&nul, x).unwrap()
            });
        }
    }
}

#[test]
fn narrow_central_region_and_two_decisive_tails() {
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
    let mut rng = planning::Rng::new(60031);
    compare_simulation(&study, design, rates, 1_120_000, &mut rng, |x| {
        let z = (x - centre) / se;
        3.0 * z * z / 8.0 - 2.0_f64.ln()
    });
}

#[test]
fn normal_priors_on_both_hypotheses() {
    // Different analysis-prior variances produce a curved log BF. Each
    // marginal is normal with variance equal to prior plus sampling variance.
    let mut rng = planning::Rng::new(32091);
    for (se, effect, cutoff) in [(0.5, 0.0, 1.0), (0.25, -0.5, 3.0), (0.125, 0.5, 10.0)] {
        let design = normal(se);
        let mut study = study(vec![design]);
        study.alt = NormalPrior::new(-0.35, 0.55, (None, None)).unwrap().into();
        study.nul = NormalPrior::new(0.15, 0.1, (None, None)).unwrap().into();
        study.effect = effect;
        study.cutoff = cutoff;
        let rates = planned_rates(&study).unwrap()[0].unwrap();
        compare_simulation(&study, design, rates, 1_120_000, &mut rng, |x| {
            rmath::dnorm(x, -0.35, se.hypot(0.55), true).unwrap()
                - rmath::dnorm(x, 0.15, se.hypot(0.1), true).unwrap()
        });
    }
}

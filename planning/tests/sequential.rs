use bayesplay::prelude::*;
use planning::{PlanningError, SequentialStudy, Support, sequential_rates};

fn point(x: f64) -> Prior {
    PointPrior::new(x).unwrap().into()
}
fn normal(se: f64) -> Likelihood {
    NormalLikelihood::new(0., se).unwrap().into()
}
fn one(n: f64) -> Likelihood {
    NoncentralDLikelihood::new(0., n).unwrap().into()
}
fn two(a: f64, b: f64) -> Likelihood {
    NoncentralD2Likelihood::new(0., a, b).unwrap().into()
}
fn study(looks: Vec<Likelihood>) -> SequentialStudy {
    SequentialStudy::new(looks, point(0.5), point(-0.5), 0.2, 3.)
}

fn normal_study(sizes: Vec<usize>, sd: f64) -> SequentialStudy {
    SequentialStudy::normal(sizes, sd, point(0.5), point(-0.5), 0.2, 3.)
}

#[test]
fn one_look_agrees_with_independent_sign_probabilities() {
    // For symmetric point hypotheses and cutoff 1, H1 wins exactly when
    // the observed mean (or difference in means) is positive. Sample SDs
    // are positive almost surely, so standardization preserves that sign.
    for (mut s, se) in [
        (normal_study(vec![100], 3.), 0.3),
        (study(vec![one(9.)]), 1. / 3.),
        (study(vec![two(8., 24.)]), 1. / 6_f64.sqrt()),
    ] {
        s.cutoff = 1.;
        s.studies = 10_000;
        let out = sequential_rates(&s).unwrap().unwrap();
        let p = rmath::pnorm(0., s.effect, se, false, false).unwrap();
        assert!((out.rates.h1 - p).abs() < 4. * (p * (1. - p) / s.studies as f64).sqrt());
        assert_eq!(out.rates.inconclusive, 0.);
        assert_eq!(out.ended_at, [1.]);
        assert_eq!(out.ended_by, [1.]);
    }
}

#[test]
fn paths_reproduce_cumulative_raw_group_data_and_stopping_summaries() {
    // One arm can stay fixed between looks. Replay raw data with a separate
    // two-pass mean and within-group SS calculation.
    let sizes = [(3, 4), (6, 4), (7, 12)];
    let mut s = study(
        sizes
            .iter()
            .map(|&(a, b)| two(a as f64, b as f64))
            .collect(),
    );
    s.studies = 256;
    s.keep_paths = s.studies + 1;
    let out = sequential_rates(&s).unwrap().unwrap();
    let moments = |v: &[f64]| {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        (mean, v.iter().map(|x| (x - mean).powi(2)).sum::<f64>())
    };
    let mut counts = [[0usize; 3]; 3];
    let mut total_size = 0;
    let models: Vec<_> = sizes
        .iter()
        .map(|&(a, b)| two(a as f64, b as f64))
        .map(|l| ((l * s.alt).predictive(), (l * s.nul).predictive()))
        .collect();
    for (i, path) in out.paths.iter().enumerate() {
        let mut rng = planning::Rng::new(s.seed + i as u64);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (j, &(n, m)) in sizes.iter().enumerate() {
            a.extend((a.len()..n).map(|_| s.effect + rng.normal()));
            b.extend((b.len()..m).map(|_| rng.normal()));
            let (ma, ssa) = moments(&a);
            let (mb, ssb) = moments(&b);
            let d = (ma - mb) / ((ssa + ssb) / (n + m - 2) as f64).sqrt();
            let score = models[j].0.log_predictive_ratio(&models[j].1, d).unwrap();
            assert!((path[j].ln() - score).abs() < 1e-10);
            let decision = Support::of_log(score, s.cutoff.ln());
            if decision != Support::Inconclusive || j == 2 {
                assert_eq!(path.len(), j + 1);
                counts[j][match decision {
                    Support::H0 => 0,
                    Support::Inconclusive => 1,
                    Support::H1 => 2,
                }] += 1;
                total_size += n + m;
                break;
            }
        }
    }
    assert_eq!(out.paths.len(), s.studies);
    assert!(counts[0][0] + counts[0][2] > 0 && counts[2][1] > 0);
    let share = |n: usize| n as f64 / s.studies as f64;
    let (mut h0, mut h1, mut ended) = (0, 0, 0);
    for (j, [a, b, c]) in counts.into_iter().enumerate() {
        h0 += a;
        h1 += c;
        ended += a + b + c;
        assert_eq!(
            (out.stopped[j].h0, out.stopped[j].h1),
            (share(h0), share(h1))
        );
        assert_eq!(out.ended_at[j], share(a + b + c));
        assert_eq!(out.ended_by[j], share(ended));
    }
    assert_eq!(out.average_size, share(total_size));
    assert_eq!(
        (out.rates.h0, out.rates.inconclusive, out.rates.h1),
        (share(h0), share(counts[2][1]), share(h1))
    );
    let mut expected = out;
    expected.paths.truncate(3);
    s.keep_paths = 3;
    assert_eq!(sequential_rates(&s).unwrap().unwrap(), expected);
}

#[test]
fn normal_looks_use_cumulative_participants_and_known_sd() {
    let sizes = [25, 50, 100];
    let sd = 2.0;
    let mut s = normal_study(sizes.to_vec(), sd);
    s.studies = 128;
    s.keep_paths = s.studies;
    let out = sequential_rates(&s).unwrap().unwrap();
    let mut total = 0;
    for (i, path) in out.paths.iter().enumerate() {
        let mut rng = planning::Rng::new(s.seed + i as u64);
        let mut sum = 0.;
        let mut previous = 0;
        for (j, n) in sizes.into_iter().enumerate() {
            for _ in previous..n {
                sum += s.effect + sd * rng.normal();
            }
            previous = n;
            // With point hypotheses ±0.5, log BF = sample mean / SE² = sum / SD².
            let score = sum / (sd * sd);
            assert!((path[j].ln() - score).abs() < 1e-10);
            if score.abs() >= s.cutoff.ln() || j + 1 == sizes.len() {
                assert_eq!(path.len(), j + 1);
                total += n;
                break;
            }
        }
    }
    assert!(out.ended_at[0] > 0. && out.ended_at[2] > 0.);
    assert_eq!(out.average_size, total as f64 / s.studies as f64);
}

#[test]
fn invalid_schedules_are_rejected_before_sampling() {
    for looks in [
        vec![normal(1.), one(10.)],
        vec![normal(0.3)],
        vec![one(3.5)],
        vec![one(10.), one(9.)],
        vec![two(3., 4.), two(2., 6.)],
        vec![two(3., 4.), two(3., 4.)],
        vec![BinomialLikelihood::new(0., 3.).unwrap().into()],
    ] {
        assert!(matches!(
            sequential_rates(&study(looks)),
            Err(PlanningError::InvalidDesign { .. })
        ));
    }
    for (sizes, sd) in [
        (vec![0], 1.),
        (vec![5, 5], 1.),
        (vec![5, 4], 1.),
        (vec![5], 0.),
        (vec![5], -1.),
        (vec![5], f64::NAN),
        (vec![5], f64::INFINITY),
    ] {
        assert!(matches!(
            sequential_rates(&normal_study(sizes, sd)),
            Err(PlanningError::InvalidDesign { .. })
        ));
    }
    let mut s = study(vec![]);
    assert_eq!(sequential_rates(&s), Err(PlanningError::NoDesigns));
    s.studies = 0;
    assert_eq!(sequential_rates(&s), Err(PlanningError::NoStudies));
}

#[test]
fn narrow_decision_region_uses_direct_bayes_factors() {
    let alt = UniformPrior::new(-0.1, 0.7).unwrap().into();
    let nul = UniformPrior::new(-15., 16.).unwrap().into();
    let mut s = SequentialStudy::normal(vec![80], 1., alt, nul, 0.3, 38.73618113);
    s.studies = 1000;
    s.keep_paths = 0;
    let out = sequential_rates(&s).unwrap().unwrap();
    let mut decisive = 0;
    for i in 0..s.studies {
        let mut rng = planning::Rng::new(s.seed + i as u64);
        let x = (0..80).map(|_| s.effect + rng.normal()).sum::<f64>() / 80.0;
        let mass = |lo, hi| {
            let cdf = |z| rmath::pnorm(z, x, 1. / 80_f64.sqrt(), true, false).unwrap();
            (cdf(hi) - cdf(lo)) / (hi - lo)
        };
        decisive += usize::from(mass(-0.1, 0.7) / mass(-15., 16.) >= s.cutoff);
    }
    assert!(decisive > 0 && decisive < s.studies);
    assert_eq!(out.rates.h1, decisive as f64 / s.studies as f64);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_worker_count_preserves_seeded_results() {
    let s = study(vec![one(4.), one(12.)]);
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| sequential_rates(&s).unwrap().unwrap())
    };
    assert_eq!(run(1), run(4));
}

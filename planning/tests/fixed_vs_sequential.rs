//! Compare the public fixed-n and sequential planners for the same designs.

use bayesplay::prelude::*;
use planning::{
    PlannedRates, PlannedStudy, SequentialStudy, Stopping, Support, planned_rates, sequential_rates,
};

// Fixed planning extends the outermost decisions beyond its search window.
// The documented generating mass outside that window is at most 0.0001.
const FIXED_TAIL_BUDGET: f64 = 0.0001;
// Two-sided exact binomial checks use 1e-6 per tail. Even with hundreds of
// comparisons the union bound on false rejection remains small.
const MIN_TAIL: f64 = 1e-6;

fn point(x: f64) -> Prior {
    PointPrior::new(x).unwrap().into()
}

fn normal(n: usize, sd: f64) -> Likelihood {
    NormalLikelihood::new(0.0, sd / (n as f64).sqrt())
        .unwrap()
        .into()
}

fn one(n: usize) -> Likelihood {
    NoncentralDLikelihood::new(0.0, n as f64).unwrap().into()
}

fn two(n1: usize, n2: usize) -> Likelihood {
    NoncentralD2Likelihood::new(0.0, n1 as f64, n2 as f64)
        .unwrap()
        .into()
}

fn fixed(label: &str, study: &SequentialStudy, designs: &[Likelihood]) -> Vec<PlannedRates> {
    planned_rates(&PlannedStudy {
        likelihoods: designs.to_vec(),
        alt: study.alt,
        nul: study.nul,
        effect: study.effect,
        cutoff: study.cutoff,
    })
    .unwrap_or_else(|err| panic!("{label}: fixed planning failed: {err}"))
    .into_iter()
    .enumerate()
    .map(|(look, rates)| rates.unwrap_or_else(|| panic!("{label}: unresolved fixed look {look}")))
    .collect()
}

fn simulate(label: &str, study: &mut SequentialStudy, studies: usize) -> Stopping {
    study.studies = studies;
    study.seed = 20261209;
    study.keep_paths = 0;
    sequential_rates(study)
        .unwrap_or_else(|err| panic!("{label}: sequential planning failed: {err}"))
        .unwrap_or_else(|| panic!("{label}: unresolved sequential plan"))
}

fn probabilities(rates: PlannedRates) -> [f64; 3] {
    [rates.h0, rates.inconclusive, rates.h1]
}

fn assert_binomial(label: &str, observed: f64, n: usize, lower: f64, upper: f64) {
    assert!(
        (0.0..=1.0).contains(&observed),
        "{label}: invalid share {observed}"
    );
    let n = n as f64;
    let count = (observed * n).round();
    assert!(
        (observed * n - count).abs() < 1e-8,
        "{label}: noninteger count"
    );
    // Use the most favourable probability for each tail of a composite null.
    let lower_tail = rmath::pbinom(count, n, lower.max(0.0), true, false).unwrap();
    let upper_tail = rmath::pbinom(count - 1.0, n, upper.min(1.0), false, false).unwrap();
    assert!(
        lower_tail.min(upper_tail) >= MIN_TAIL,
        "{label}: {count}/{n}, expected probability in [{lower:.8}, {upper:.8}], \
         binomial tails {lower_tail:.3e}, {upper_tail:.3e}"
    );
}

fn check_single_look(label: &str, mut study: SequentialStudy, design: Likelihood, studies: usize) {
    let expected = fixed(label, &study, &[design])[0];
    let simulated = simulate(label, &mut study, studies);
    for ((outcome, observed), p) in ["H0", "inconclusive", "H1"]
        .into_iter()
        .zip(probabilities(simulated.rates))
        .zip(probabilities(expected))
    {
        assert_binomial(
            &format!(
                "{label}: effect={}, cutoff={}, {outcome}",
                study.effect, study.cutoff
            ),
            observed,
            studies,
            p - FIXED_TAIL_BUDGET,
            p + FIXED_TAIL_BUDGET,
        );
    }
    assert_eq!(simulated.ended_at, [1.0], "{label}");
    assert_eq!(simulated.ended_by, [1.0], "{label}");
    assert_eq!(simulated.stopped[0].h0, simulated.rates.h0, "{label}");
    assert_eq!(simulated.stopped[0].h1, simulated.rates.h1, "{label}");
}

#[test]
fn fixed_n_normal_rates_match_analytic_boundaries() {
    let sd = 1.7;
    let (alt, nul) = (0.65, -0.15);
    let sizes = [4, 7, 12, 25, 60, 150];
    for effect in [nul, alt, 0.0, 0.25, -0.45] {
        for cutoff in [1.0, 1.5, 3.0, 10.0] {
            let study =
                SequentialStudy::normal(sizes.to_vec(), sd, point(alt), point(nul), effect, cutoff);
            let designs = sizes.map(|n| normal(n, sd));
            let rates = fixed("analytic normal boundaries", &study, &designs);
            // The Bayes factor is linear in the sample sum, so its thresholds
            // sit symmetrically about the midpoint of the two point priors.
            let offset = cutoff.ln() * sd * sd / (alt - nul);
            for (i, n) in sizes.iter().enumerate() {
                let midpoint = *n as f64 * (alt + nul) / 2.0;
                let se = sd * (*n as f64).sqrt();
                let mean = effect * *n as f64;
                let h0 = rmath::pnorm(midpoint - offset, mean, se, true, false).unwrap();
                let h1 = rmath::pnorm(midpoint + offset, mean, se, false, false).unwrap();
                let label =
                    format!("analytic normal boundaries, n={n}, effect={effect}, cutoff={cutoff}");
                assert!((rates[i].h0 - h0).abs() < 1e-9, "{label}, H0");
                assert!((rates[i].h1 - h1).abs() < 1e-9, "{label}, H1");
                assert!(
                    (rates[i].inconclusive - (1.0 - h0 - h1)).abs() < 1e-9,
                    "{label}, inconclusive"
                );
            }
        }
    }
}

#[test]
fn one_look_matches_fixed_n_for_point_hypotheses() {
    for (alt, nul) in [(0.65, -0.15), (-0.15, 0.65)] {
        for effect in [nul, alt, 0.25, -0.45] {
            for cutoff in [1.0, 3.0, 10.0] {
                let (alt, nul) = (point(alt), point(nul));
                check_single_look(
                    "normal mean, nonunit population SD",
                    SequentialStudy::normal(vec![18], 1.7, alt, nul, effect, cutoff),
                    normal(18, 1.7),
                    4096,
                );
                for (name, design) in [
                    ("one-group d", one(12)),
                    ("unbalanced two-group d", two(7, 19)),
                ] {
                    check_single_look(
                        name,
                        SequentialStudy::new(vec![design], alt, nul, effect, cutoff),
                        design,
                        4096,
                    );
                }
            }
        }
    }
}

#[test]
fn one_look_matches_fixed_n_for_continuous_priors() {
    let gaussian = NormalPrior::new(0.0, 0.8, (None, None)).unwrap().into();
    let interval = UniformPrior::new(-0.2, 0.7).unwrap().into();
    let half_cauchy = CauchyPrior::new(0.0, 0.707, (Some(0.0), None))
        .unwrap()
        .into();
    for (label, alt, nul, effect, cutoff) in [
        ("two decisive tails", gaussian, point(0.0), 0.0, 1.5),
        ("continuous null", point(0.3), gaussian, 0.3, 2.0),
        ("two continuous priors", interval, gaussian, -0.35, 3.0),
        ("one-sided alternative", half_cauchy, point(0.0), 0.5, 3.0),
    ] {
        check_single_look(
            label,
            SequentialStudy::normal(vec![16], 1.25, alt, nul, effect, cutoff),
            normal(16, 1.25),
            4096,
        );
    }
    for (label, design, effect) in [
        ("one-group d with half-Cauchy", one(14), 0.0),
        ("two-group d with half-Cauchy", two(9, 15), 0.55),
    ] {
        check_single_look(
            label,
            SequentialStudy::new(vec![design], half_cauchy, point(0.0), effect, 3.0),
            design,
            2048,
        );
    }
}

#[test]
fn one_look_matches_fixed_n_for_a_narrow_evidence_region() {
    let label = "narrow central H1 region";
    let alt = UniformPrior::new(-0.1, 0.7).unwrap().into();
    let nul = UniformPrior::new(-15.0, 16.0).unwrap().into();
    // Just below the peak BF, so only a narrow interval supports H1.
    let study = SequentialStudy::normal(vec![80], 1.0, alt, nul, 0.3, 38.73618113);
    let design = normal(80, 1.0);
    let expected = fixed(label, &study, &[design])[0];
    assert!((0.001..0.15).contains(&expected.h1), "{expected:?}");
    check_single_look(label, study, design, 8192);
}

#[test]
fn identical_hypotheses_give_exact_ties_or_exact_inconclusives() {
    let (first, last) = (12, 25);
    let sizes = [first, last];
    for prior in [point(0.25), UniformPrior::new(-0.25, 0.75).unwrap().into()] {
        for (cutoff, rates, ended_at, average_size) in [
            (1.0, [0.0, 0.0, 1.0], [1.0, 0.0], first),
            (3.0, [0.0, 1.0, 0.0], [0.0, 1.0], last),
        ] {
            let mut study =
                SequentialStudy::normal(sizes.to_vec(), 1.0, prior, prior, -0.2, cutoff);
            let fixed_rates = fixed(
                "identical hypotheses",
                &study,
                &sizes.map(|n| normal(n, 1.0)),
            );
            assert!(fixed_rates.into_iter().all(|r| probabilities(r) == rates));
            let result = simulate("identical hypotheses", &mut study, 64);
            assert_eq!(probabilities(result.rates), rates);
            assert_eq!(result.ended_at, ended_at);
            assert_eq!(result.average_size, average_size as f64);
        }
    }
}

fn check_multiple_looks(
    label: &str,
    mut study: SequentialStudy,
    designs: &[Likelihood],
    sizes: &[usize],
    samples: usize,
) {
    let marginals = fixed(label, &study, designs);
    let result = simulate(label, &mut study, samples);
    assert_eq!(result.stopped.len(), sizes.len(), "{label}");
    assert_eq!(result.ended_at.len(), sizes.len(), "{label}");
    assert_eq!(result.ended_by.len(), sizes.len(), "{label}");
    let mut previous = [0.0; 2];
    let mut sum = [0.0; 2];
    let mut max_decisive: f64 = 0.0;
    for (i, (fixed, stopped)) in marginals.iter().zip(&result.stopped).enumerate() {
        let decisive = [fixed.h0, fixed.h1];
        let cumulative = [stopped.h0, stopped.h1];
        // Cumulative stopped shares can only grow, and never exceed one.
        assert!(
            cumulative[0] >= previous[0] && cumulative[1] >= previous[1],
            "{label}, look {i}: stopped shares decreased"
        );
        assert!(
            cumulative[0] + cumulative[1] <= 1.0 + 1e-12,
            "{label}, look {i}: stopped shares exceed one"
        );
        for h in 0..2 {
            let message = format!("{label}, look {i}, H{h}");
            let eps = FIXED_TAIL_BUDGET;
            // New Hh stops are a subset of the fixed-n Hh decisions at
            // this look. Conversely, such a decision can be missed
            // only if the study has already stopped.
            let earlier = previous[0] + previous[1];
            assert_binomial(
                &message,
                cumulative[h] - previous[h],
                samples,
                if i == 0 { decisive[h] - eps } else { 0.0 },
                decisive[h] + eps,
            );
            sum[h] += decisive[h];
            assert_binomial(
                &message,
                cumulative[h],
                samples,
                0.0,
                sum[h] + (i + 1) as f64 * eps,
            );
            // Everyone decisive at look i must have stopped by i,
            // though an earlier stop might have been for the other H.
            assert_binomial(
                &message,
                earlier + cumulative[h] - previous[h],
                samples,
                decisive[h] - eps,
                1.0,
            );
        }
        max_decisive = max_decisive.max(fixed.h0 + fixed.h1);
        let total = cumulative[0] + cumulative[1];
        assert_binomial(
            &format!("{label}, look {i}, decisive"),
            total,
            samples,
            max_decisive - FIXED_TAIL_BUDGET,
            sum[0] + sum[1] + (i + 1) as f64 * FIXED_TAIL_BUDGET,
        );
        if i + 1 < sizes.len() {
            assert!(
                (result.ended_by[i] - total).abs() < 1e-12,
                "{label}, look {i}"
            );
            assert!(
                (result.ended_by[i + 1] - result.ended_by[i] - result.ended_at[i + 1]).abs()
                    < 1e-12,
                "{label}, look {i}"
            );
        }
        previous = cumulative;
    }
    let average: f64 = result
        .ended_at
        .iter()
        .zip(sizes)
        .map(|(p, n)| p * *n as f64)
        .sum();
    assert!((result.average_size - average).abs() < 1e-12, "{label}");
    assert!(
        (result.ended_by[0] - result.ended_at[0]).abs() < 1e-12,
        "{label}"
    );
    assert_eq!(result.ended_by.last(), Some(&1.0), "{label}");
}

#[test]
fn multiple_looks_respect_fixed_n_marginal_probability_bounds() {
    let samples = 8192;
    let alt = point(0.65);
    let nul = point(-0.15);
    for effect in [-0.15, 0.25, 0.65] {
        let normal_sizes = [8, 20, 45];
        let one_group = [one(8), one(15), one(30)];
        // One arm can remain unchanged at a look.
        let two_group = [two(6, 9), two(6, 14), two(16, 22)];
        for (label, study, designs, sizes) in [
            (
                "normal",
                SequentialStudy::normal(normal_sizes.to_vec(), 1.8, alt, nul, effect, 3.0),
                normal_sizes.map(|n| normal(n, 1.8)),
                normal_sizes,
            ),
            (
                "one-group d",
                SequentialStudy::new(one_group.to_vec(), alt, nul, effect, 3.0),
                one_group,
                [8, 15, 30],
            ),
            (
                "two-group d",
                SequentialStudy::new(two_group.to_vec(), alt, nul, effect, 3.0),
                two_group,
                [15, 20, 38],
            ),
        ] {
            check_multiple_looks(
                &format!("{label}, effect={effect}"),
                study,
                &designs,
                &sizes,
                samples,
            );
        }
    }
}

#[test]
fn long_schedules_respect_fixed_n_marginal_probability_bounds() {
    let sizes: [usize; 10] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    let designs = sizes.map(|n| normal(n, 1.4));
    let study = SequentialStudy::normal(sizes.to_vec(), 1.4, point(0.55), point(-0.05), 0.25, 3.0);
    check_multiple_looks("ten-look normal", study, &designs, &sizes, 4096);
}

#[test]
fn cutoff_one_stops_every_study_at_the_first_look() {
    let alt = point(0.5);
    let nul = point(-0.2);
    let normal_sizes = [12, 30, 55];
    let one_group = [one(12), one(24), one(40)];
    let two_group = [two(6, 9), two(10, 18), two(18, 26)];
    let samples = 8192;
    for (label, study, designs, sizes) in [
        (
            "normal",
            SequentialStudy::normal(normal_sizes.to_vec(), 1.3, alt, nul, 0.2, 1.0),
            normal_sizes.map(|n| normal(n, 1.3)),
            normal_sizes,
        ),
        (
            "one-group d",
            SequentialStudy::new(one_group.to_vec(), alt, nul, 0.2, 1.0),
            one_group,
            [12, 24, 40],
        ),
        (
            "two-group d",
            SequentialStudy::new(two_group.to_vec(), alt, nul, 0.2, 1.0),
            two_group,
            [15, 28, 44],
        ),
    ] {
        let first = fixed(label, &study, &[designs[0]])[0];
        assert_eq!(first.inconclusive, 0.0, "{label}");
        let mut study = study;
        let result = simulate(label, &mut study, samples);
        // With equal thresholds every Bayes factor is decisive, so no study
        // can reach a later look.
        assert_eq!(result.ended_at[0], 1.0, "{label}");
        assert_eq!(result.ended_by[0], 1.0, "{label}");
        assert!(result.ended_at.iter().skip(1).all(|&p| p == 0.0), "{label}");
        assert!(
            (result.average_size - sizes[0] as f64).abs() < 1e-12,
            "{label}"
        );
        for (outcome, observed, expected) in [
            ("H0", result.rates.h0, first.h0),
            ("H1", result.rates.h1, first.h1),
        ] {
            assert_binomial(
                &format!("{label}, {outcome}"),
                observed,
                samples,
                expected,
                expected,
            );
        }
    }
}

#[test]
fn recorded_paths_stop_at_their_first_decisive_bayes_factor() {
    let sizes = [10, 25, 50];
    let mut study = SequentialStudy::normal(sizes.to_vec(), 1.2, point(0.5), point(0.0), 0.25, 3.0);
    study.studies = 256;
    study.seed = 20261209;
    study.keep_paths = 5;
    let result = sequential_rates(&study).unwrap().unwrap();
    assert_eq!(result.paths.len(), 5);
    for (i, path) in result.paths.iter().enumerate() {
        assert!(!path.is_empty(), "path {i}");
        assert!(path.len() <= sizes.len(), "path {i}");
        assert!(
            path.iter().all(|bf| bf.is_finite() && *bf >= 0.0),
            "path {i}"
        );
        for (look, bf) in path[..path.len() - 1].iter().enumerate() {
            assert_eq!(
                Support::of(*bf, study.cutoff),
                Support::Inconclusive,
                "path {i}, look {look}: a decisive look should have stopped the study"
            );
        }
        let last = *path.last().unwrap();
        if path.len() < sizes.len() {
            assert_ne!(
                Support::of(last, study.cutoff),
                Support::Inconclusive,
                "path {i}: a non-final look must be decisive"
            );
        }
    }
}

#[test]
fn two_normal_looks_match_the_joint_sampling_distribution() {
    let (first, last) = (12, 40);
    let sd = 1.6;
    // The first sum and the additional sum are independent normals. Integrate
    // over the inconclusive first-look interval, then condition on the first
    // sum to compute each possible decision at the second look.
    let alt = 0.65;
    let nul = -0.15;
    for (effect, cutoff) in [(-0.15, 3.0_f64), (0.25, 3.0), (0.65, 3.0), (0.25, 10.0)] {
        let mut study = SequentialStudy::normal(
            vec![first, last],
            sd,
            point(alt),
            point(nul),
            effect,
            cutoff,
        );
        let label = format!("two-look normal, effect={effect}, cutoff={cutoff}");
        // For point hypotheses, log BF is linear in the cumulative sum.
        let offset = cutoff.ln() * sd * sd / (alt - nul);
        let boundaries = |n: usize| {
            let midpoint = n as f64 * (alt + nul) / 2.0;
            (midpoint - offset, midpoint + offset)
        };
        let (lo1, hi1) = boundaries(first);
        let (lo2, hi2) = boundaries(last);
        let cdf = |x, mean, scale, lower| rmath::pnorm(x, mean, scale, lower, false).unwrap();
        let se1 = sd * (first as f64).sqrt();
        let mean1 = effect * first as f64;
        let early_h0 = cdf(lo1, mean1, se1, true);
        let early_h1 = cdf(hi1, mean1, se1, false);
        let added = (last - first) as f64;
        let late = |boundary, lower| {
            rmath::integrate(
                |sum| {
                    rmath::dnorm(sum, mean1, se1, false).unwrap()
                        * cdf(boundary - sum, added * effect, sd * added.sqrt(), lower)
                },
                lo1,
                hi1,
            )
            .unwrap()
            .value
        };
        let h0 = early_h0 + late(lo2, true);
        let h1 = early_h1 + late(hi2, false);
        let fixed_rates = fixed(&label, &study, &[normal(first, sd), normal(last, sd)]);
        for (i, (p0, p1)) in [
            (early_h0, early_h1),
            (
                cdf(lo2, effect * last as f64, sd * (last as f64).sqrt(), true),
                cdf(hi2, effect * last as f64, sd * (last as f64).sqrt(), false),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                (fixed_rates[i].h0 - p0).abs() < 1e-9,
                "{label}, fixed H0 look {i}"
            );
            assert!(
                (fixed_rates[i].h1 - p1).abs() < 1e-9,
                "{label}, fixed H1 look {i}"
            );
        }
        let samples = 32_768;
        let result = simulate(&label, &mut study, samples);
        for (name, observed, expected) in [
            ("first H0", result.stopped[0].h0, early_h0),
            ("first H1", result.stopped[0].h1, early_h1),
            (
                "late H0",
                result.rates.h0 - result.stopped[0].h0,
                h0 - early_h0,
            ),
            (
                "late H1",
                result.rates.h1 - result.stopped[0].h1,
                h1 - early_h1,
            ),
            (
                "final inconclusive",
                result.rates.inconclusive,
                1.0 - h0 - h1,
            ),
        ] {
            assert_binomial(
                &format!("{label}, {name}"),
                observed,
                samples,
                expected,
                expected,
            );
        }
    }
}

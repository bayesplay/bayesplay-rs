//! What a sweep and a grid test, in what order, and what they do with values
//! that make no prior. The expectations that come from the app are from
//! `bayesplay-web/tests/robustness.test.tsx`.

use bayesplay::prelude::*;
use robustness::{
    Comparison, Cutoff, Grid, ParamRange, PriorParam, RobustnessError, Support, grid, sweep,
};

fn point_null() -> Prior {
    PointPrior::new(0.0).unwrap().into()
}

/// A Bayes factor the way the engine computes a single one.
fn direct_bf10(likelihood: Likelihood, alternative: Prior, null: Prior) -> Option<f64> {
    let m1 = (likelihood * alternative).integral().ok()?;
    let m0 = (likelihood * null).integral().ok()?;
    let bf = m1 / m0;
    (bf.is_finite() && bf >= 0.0).then_some(bf)
}

fn tally(support: &[Option<Support>]) -> (usize, usize, usize, usize) {
    let count = |wanted| support.iter().filter(|s| **s == wanted).count();
    (
        count(Some(Support::H0)),
        count(Some(Support::Inconclusive)),
        count(Some(Support::H1)),
        count(None),
    )
}

/// The app's default model, with the two-sided version of its prior.
fn default_model() -> Comparison {
    Comparison {
        likelihood: NoncentralDLikelihood::new(0.48, 40.0).unwrap().into(),
        alternative: CauchyPrior::new(0.0, 0.707, (None, None)).unwrap().into(),
        null: point_null(),
    }
}

fn uniform_model() -> Comparison {
    Comparison {
        likelihood: NormalLikelihood::new(12.0, 4.0).unwrap().into(),
        alternative: UniformPrior::new(10.0, 20.0).unwrap().into(),
        null: point_null(),
    }
}

/// A spread of likelihoods, alternatives, nulls and varied parameters. It
/// includes range limits, a null that isn't a point, and a t statistic large
/// enough for the engine to use its approximation.
fn assorted() -> Vec<(Comparison, ParamRange)> {
    let half_cauchy: Prior = CauchyPrior::new(0.0, 0.707, (Some(0.0), None))
        .unwrap()
        .into();
    vec![
        (
            Comparison {
                likelihood: NormalLikelihood::new(5.5, 32.35).unwrap().into(),
                alternative: NormalPrior::new(0.0, 13.3, (Some(0.0), None))
                    .unwrap()
                    .into(),
                null: point_null(),
            },
            ParamRange::new(PriorParam::Sd, 5.0, 30.0, 12),
        ),
        (
            Comparison {
                likelihood: NormalLikelihood::new(5.5, 32.35).unwrap().into(),
                alternative: NormalPrior::new(0.0, 13.3, (Some(0.0), Some(40.0)))
                    .unwrap()
                    .into(),
                null: point_null(),
            },
            ParamRange::new(PriorParam::Ul, 20.0, 80.0, 12),
        ),
        (
            Comparison {
                likelihood: StudentTLikelihood::new(5.0, 11.0, 12.0).unwrap().into(),
                alternative: StudentTPrior::new(0.0, 15.0, 3.0, (None, None))
                    .unwrap()
                    .into(),
                null: point_null(),
            },
            ParamRange::new(PriorParam::Df, 1.5, 30.0, 12),
        ),
        (
            Comparison {
                likelihood: NoncentralDLikelihood::new(0.48, 40.0).unwrap().into(),
                alternative: half_cauchy,
                null: point_null(),
            },
            ParamRange::new(PriorParam::Scale, 0.3535, 1.414, 12),
        ),
        (
            Comparison {
                likelihood: NoncentralDLikelihood::new(0.48, 40.0).unwrap().into(),
                alternative: half_cauchy,
                null: point_null(),
            },
            ParamRange::new(PriorParam::Ll, -0.5, 0.25, 12),
        ),
        (
            // |t| is about 17, so the Bayes factor is the engine's approximation.
            Comparison {
                likelihood: NoncentralDLikelihood::new(2.7, 40.0).unwrap().into(),
                alternative: half_cauchy,
                null: point_null(),
            },
            ParamRange::new(PriorParam::Scale, 0.3535, 1.414, 12),
        ),
        (
            Comparison {
                likelihood: NoncentralD2Likelihood::new(0.3, 25.0, 30.0).unwrap().into(),
                alternative: CauchyPrior::new(0.2, 0.5, (None, None)).unwrap().into(),
                null: NormalPrior::new(0.0, 0.05, (None, None)).unwrap().into(),
            },
            ParamRange::new(PriorParam::Location, -0.5, 0.5, 12),
        ),
        (
            Comparison {
                likelihood: NoncentralTLikelihood::new(2.2, 28.0).unwrap().into(),
                alternative: NormalPrior::new(1.0, 2.0, (None, None)).unwrap().into(),
                null: point_null(),
            },
            ParamRange::new(PriorParam::Mean, -1.0, 4.0, 12),
        ),
        (
            Comparison {
                likelihood: BinomialLikelihood::new(7.0, 10.0).unwrap().into(),
                alternative: BetaPrior::new(2.0, 2.0, (None, None)).unwrap().into(),
                null: PointPrior::new(0.5).unwrap().into(),
            },
            ParamRange::new(PriorParam::Alpha, 0.5, 6.0, 12),
        ),
        (
            Comparison {
                likelihood: VarianceRatioLikelihood::new(1.4, 8.0).unwrap().into(),
                alternative: BetaPrimePrior::new(2.3, (None, None)).unwrap().into(),
                null: PointPrior::new(1.0).unwrap().into(),
            },
            ParamRange::new(PriorParam::Alpha, 1.0, 5.0, 12),
        ),
        (
            uniform_model(),
            ParamRange::new(PriorParam::Max, 12.0, 40.0, 12),
        ),
    ]
}

#[test]
fn every_bayes_factor_in_a_sweep_equals_a_single_one() {
    for (comparison, range) in assorted() {
        let result = sweep(&comparison, &range).unwrap();
        assert_eq!(result.values().len(), result.bf10().len());
        assert!(result.bf10().iter().any(Option::is_some), "{comparison:?}");
        for (&value, &bf10) in result.values().iter().zip(result.bf10()) {
            let alternative = range.param.set(&comparison.alternative, value).unwrap();
            let direct = direct_bf10(comparison.likelihood, alternative, comparison.null);
            assert_eq!(bf10, direct, "{comparison:?} at {} = {value}", range.param);
        }
    }
}

#[test]
fn every_bayes_factor_in_a_grid_equals_a_single_one() {
    let comparison = Comparison {
        likelihood: StudentTLikelihood::new(10.0, 5.0, 15.0).unwrap().into(),
        alternative: NormalPrior::new(10.0, 4.0, (None, None)).unwrap().into(),
        null: point_null(),
    };
    let x = ParamRange::new(PriorParam::Mean, 5.0, 20.0, 5);
    let y = ParamRange::new(PriorParam::Sd, 2.0, 8.0, 4);
    let result = grid(&comparison, &x, &y).unwrap();
    for (j, &sd) in result.y.iter().enumerate() {
        for (i, &mean) in result.x.iter().enumerate() {
            let alternative: Prior = NormalPrior::new(mean, sd, (None, None)).unwrap().into();
            let direct = direct_bf10(comparison.likelihood, alternative, comparison.null);
            assert_eq!(result.at(i, j), direct, "normal({mean}, {sd})");
        }
    }
}

#[test]
fn the_models_own_value_is_tested_once() {
    let model = default_model();
    let own_at = |lower, upper, steps| {
        let result = sweep(
            &model,
            &ParamRange::new(PriorParam::Scale, lower, upper, steps),
        )
        .unwrap();
        let times = result.values().iter().filter(|v| **v == 0.707).count();
        assert_eq!(times, 1, "{lower} to {upper}");
        assert!(result.values().is_sorted());
        assert_eq!(result.values()[result.original().unwrap()], 0.707);
        (result.original().unwrap(), result.values().len())
    };

    // Strictly inside the range and between two of the equally spaced values:
    // it is added, making one more value than the 11.
    assert_eq!(own_at(0.3535, 1.414, 10), (4, 12));
    // Already one of the equally spaced values: nothing is added.
    assert_eq!(own_at(0.207, 1.207, 2), (1, 3));
    // At either end of the range: nothing is added there either.
    assert_eq!(own_at(0.707, 1.414, 10), (0, 11));
    assert_eq!(own_at(0.3535, 0.707, 10), (10, 11));
}

#[test]
fn rounded_sweep_coordinates_keep_the_first_original_index() {
    let upper = 0.707_f64;
    let lower = upper.next_down();
    let range = ParamRange::new(PriorParam::Scale, lower, upper, 3);
    let result = sweep(&default_model(), &range).unwrap();
    assert_eq!(result.values(), [lower, lower, upper, upper]);
    assert_eq!(result.original(), Some(2));
}

#[test]
fn the_bayes_factor_at_the_models_own_value_is_the_models() {
    for (comparison, range) in assorted() {
        let result = sweep(&comparison, &range).unwrap();
        // A prior with no upper limit has no place in a range of upper limits.
        let Some(own) = result.original() else {
            assert_eq!(range.param.get(&comparison.alternative).unwrap(), None);
            continue;
        };
        assert_eq!(result.bf10()[own], comparison.bf10(), "{comparison:?}");
    }
}

#[test]
fn a_range_limit_that_is_not_set_has_no_value_of_its_own() {
    let model = default_model();
    let result = sweep(&model, &ParamRange::new(PriorParam::Ll, -1.0, 0.0, 4)).unwrap();
    assert_eq!(result.values(), [-1.0, -0.75, -0.5, -0.25, 0.0]);
    assert_eq!(result.original(), None);
    assert_eq!(result.robust_range(Cutoff::default()), None);
    assert!(result.bf10().iter().all(Option::is_some));
    // Cutting off more of the side the data is not on makes better predictions.
    assert!(result.bf10().is_sorted());
}

#[test]
fn a_value_that_makes_no_prior_leaves_a_gap() {
    // A uniform prior whose minimum reaches its maximum is no prior at all.
    let result = sweep(
        &uniform_model(),
        &ParamRange::new(PriorParam::Min, 5.0, 20.0, 10),
    )
    .unwrap();
    assert_eq!(result.bf10().last(), Some(&None));
    assert!(
        result.bf10()[..result.bf10().len() - 1]
            .iter()
            .all(Option::is_some)
    );

    let cutoff = Cutoff::default();
    assert_eq!(tally(&result.support(cutoff)).3, 1);
    assert_eq!(result.regions(cutoff).last().unwrap().support, None);

    // A scale has to be greater than zero, and no gap is ever NaN.
    let result = sweep(
        &default_model(),
        &ParamRange::new(PriorParam::Scale, -1.0, 1.0, 4),
    )
    .unwrap();
    assert_eq!(result.values(), [-1.0, -0.5, 0.0, 0.5, 0.707, 1.0]);
    let computed: Vec<bool> = result.bf10().iter().map(Option::is_some).collect();
    assert_eq!(computed, [false, false, false, true, true, true]);
    assert!(result.bf10().iter().flatten().all(|bf| bf.is_finite()));
}

#[test]
fn range_limits_the_wrong_way_round_leave_a_gap() {
    let comparison = Comparison {
        likelihood: NormalLikelihood::new(5.5, 32.35).unwrap().into(),
        alternative: NormalPrior::new(0.0, 13.3, (Some(0.0), Some(40.0)))
            .unwrap()
            .into(),
        null: point_null(),
    };
    let result = sweep(
        &comparison,
        &ParamRange::new(PriorParam::Ul, -20.0, 40.0, 3),
    )
    .unwrap();
    assert_eq!(result.values(), [-20.0, 0.0, 20.0, 40.0]);
    let computed: Vec<bool> = result.bf10().iter().map(Option::is_some).collect();
    assert_eq!(computed, [false, false, true, true]);
}

#[test]
fn a_grid_is_in_rows_of_its_first_parameter() {
    // The two-parameter example from the R package, over the app's ranges.
    let comparison = Comparison {
        likelihood: NoncentralDLikelihood::new(0.2, 50.0).unwrap().into(),
        alternative: CauchyPrior::new(0.0, 1.0, (None, None)).unwrap().into(),
        null: point_null(),
    };
    let scale = ParamRange::new(PriorParam::Scale, 0.1, 2.0, 32);
    let location = ParamRange::new(PriorParam::Location, -1.0, 1.0, 32);
    let result = grid(&comparison, &scale, &location).unwrap();

    assert_eq!((result.x.len(), result.y.len()), (33, 33));
    assert_eq!(result.bf10.len(), 33 * 33);
    assert_eq!((result.x[0], result.x[32]), (0.1, 2.0));
    assert_eq!((result.y[0], result.y[32]), (-1.0, 1.0));
    assert_eq!(tally(&result.support(Cutoff::default())), (908, 181, 0, 0));

    // The second Bayes factor is for the second scale with the first location.
    let second: Prior = CauchyPrior::new(-1.0, result.x[1], (None, None))
        .unwrap()
        .into();
    assert_eq!(
        result.bf10[1],
        direct_bf10(comparison.likelihood, second, comparison.null)
    );

    // A row of the grid is the same as varying its first parameter alone,
    // apart from the model's own value, which only the sweep adds.
    let alone = sweep(&comparison, &scale).unwrap();
    let middle = result.y.iter().position(|y| *y == 0.0).unwrap();
    let row: Vec<_> = (0..33).map(|i| result.at(i, middle)).collect();
    let own = alone.original().unwrap();
    assert_eq!(alone.values()[own], 1.0);
    let mut alone = alone.bf10().to_vec();
    alone.remove(own);
    assert_eq!(row, alone);
    // The model's own prior, cauchy(0, 1), is evidence for H0, and so are the
    // wide priors around it.
    let wide = result.x.iter().position(|x| *x >= 0.95).unwrap();
    assert!(row[wide..].iter().all(|bf| bf.unwrap() <= 1.0 / 3.0));
}

#[test]
fn a_grid_has_a_gap_where_two_values_cannot_go_together() {
    // A uniform prior needs its minimum below its maximum.
    let Grid { x, y, bf10, .. } = grid(
        &uniform_model(),
        &ParamRange::new(PriorParam::Min, 5.0, 20.0, 3),
        &ParamRange::new(PriorParam::Max, 10.0, 40.0, 3),
    )
    .unwrap();
    assert_eq!(bf10.len(), 16);
    for (j, &max) in y.iter().enumerate() {
        for (i, &min) in x.iter().enumerate() {
            assert_eq!(
                bf10[j * 4 + i].is_none(),
                min >= max,
                "uniform({min}, {max})"
            );
        }
    }
}

#[test]
fn regions_cover_the_range_and_the_robust_one_holds_the_models_own_value() {
    let cutoff = Cutoff::default();
    for (comparison, range) in assorted() {
        let result = sweep(&comparison, &range).unwrap();
        let regions = result.regions(cutoff);
        assert_eq!(regions.first().unwrap().from, range.lower);
        assert_eq!(regions.last().unwrap().to, range.upper);
        for pair in regions.windows(2) {
            assert!(pair[0].to < pair[1].from);
            assert_ne!(pair[0].support, pair[1].support);
        }
        // Every tested value is in exactly one region.
        for value in result.values() {
            let holding = regions
                .iter()
                .filter(|r| r.from <= *value && *value <= r.to);
            assert_eq!(holding.count(), 1);
        }

        let Some(own) = result.original() else {
            continue;
        };
        let own = result.values()[own];
        let (lower, upper) = result.robust_range(cutoff).unwrap();
        assert!(lower <= own && own <= upper);
        let region = regions
            .iter()
            .find(|r| r.from <= own && own <= r.to)
            .unwrap();
        assert_eq!((lower, upper), (region.from, region.to));
    }
}

#[test]
fn there_is_no_robust_range_when_the_models_own_bayes_factor_failed() {
    // The alternative's own maximum is its minimum, so it is no prior.
    let comparison = Comparison {
        alternative: UniformPrior {
            min: 10.0,
            max: 10.0,
        }
        .into(),
        ..uniform_model()
    };
    assert_eq!(comparison.bf10(), None);
    let result = sweep(
        &comparison,
        &ParamRange::new(PriorParam::Max, 10.0, 40.0, 3),
    )
    .unwrap();
    assert_eq!(result.original(), Some(0));
    assert_eq!(result.bf10()[0], None);
    assert_eq!(result.robust_range(Cutoff::default()), None);
}

#[test]
fn a_request_that_cannot_be_carried_out_is_an_error() {
    let model = default_model();
    let scale = |lower, upper, steps| ParamRange::new(PriorParam::Scale, lower, upper, steps);
    let message = |range: ParamRange| sweep(&model, &range).unwrap_err().to_string();

    assert_eq!(
        message(ParamRange::new(PriorParam::Sd, 1.0, 2.0, 10)),
        "a cauchy prior has no sd"
    );
    assert_eq!(
        message(scale(f64::NAN, 1.4, 10)),
        "the range for scale needs a number at both ends"
    );
    assert_eq!(
        message(scale(2.0, 1.0, 10)),
        "the range for scale must run from a lower value to a higher one"
    );
    assert_eq!(
        message(scale(1.0, 1.0, 10)),
        "the range for scale must run from a lower value to a higher one"
    );
    assert_eq!(
        message(scale(0.5, 1.0, 0)),
        "the range for scale needs at least one step"
    );
    assert_eq!(
        message(scale(1.0, 2.0, 10)),
        "the range for scale (1 to 2) must include the model's own scale (0.707)"
    );
    assert!(matches!(
        sweep(&model, &scale(0.5, 1.0, 500_000)),
        Err(RobustnessError::TooManyPoints(_))
    ));

    let location = ParamRange::new(PriorParam::Location, -1.0, 1.0, 4);
    assert!(matches!(
        grid(&model, &scale(0.5, 1.0, 4), &scale(0.5, 1.0, 4)),
        Err(RobustnessError::DuplicateParameter(PriorParam::Scale))
    ));
    assert!(matches!(
        grid(&model, &location, &scale(1.0, 2.0, 4)),
        Err(RobustnessError::OriginalOutsideRange { .. })
    ));
    let fine = ParamRange::new(PriorParam::Location, -1.0, 1.0, 5000);
    assert!(matches!(
        grid(&model, &fine, &scale(0.5, 1.0, 5000)),
        Err(RobustnessError::TooManyPoints(_))
    ));

    // A likelihood that is not one leaves no null model to compare with.
    let broken = Comparison {
        likelihood: NormalLikelihood {
            mean: 0.0,
            se: -1.0,
        }
        .into(),
        ..model
    };
    assert!(matches!(
        sweep(&broken, &scale(0.5, 1.0, 4)),
        Err(RobustnessError::Null(_))
    ));
}

#[test]
fn consecutive_requests_cache_only_their_own_likelihood() {
    let mut model = default_model();
    let width = ParamRange::new(PriorParam::Scale, 0.0, 2.0, 8);
    let first = sweep(&model, &width).unwrap();
    model.likelihood = NoncentralDLikelihood::new(0.1, 40.0).unwrap().into();
    let second = sweep(&model, &width).unwrap();
    assert_eq!(first.values(), second.values());
    assert_ne!(first.bf10(), second.bf10());
    for (&width, &actual) in second.values().iter().zip(second.bf10()) {
        let prior = PriorParam::Scale.set(&model.alternative, width).unwrap();
        let expected = direct_bf10(model.likelihood, prior, model.null);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    }
}

#[cfg(feature = "parallel")]
#[test]
fn worker_counts_preserve_order_failures_and_scalar_bits() {
    let model = default_model();
    let scale = ParamRange::new(PriorParam::Scale, 0.0, 2.0, 256);
    let location = ParamRange::new(PriorParam::Location, -1.0, 1.0, 4);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    sweep(&model, &scale).unwrap(),
                    grid(&model, &scale, &location).unwrap(),
                )
            })
    };
    let (serial_sweep, serial_grid) = run(1);
    let (parallel_sweep, parallel_grid) = run(4);
    assert_eq!(serial_sweep, parallel_sweep);
    assert_eq!(serial_grid, parallel_grid);

    let bits = |value: Option<f64>| value.map(f64::to_bits);
    assert_eq!(parallel_sweep.bf10()[0], None);
    for (&width, &actual) in parallel_sweep.values().iter().zip(parallel_sweep.bf10()) {
        let prior = scale.param.set(&model.alternative, width).unwrap();
        assert_eq!(
            bits(actual),
            bits(direct_bf10(model.likelihood, prior, model.null))
        );
    }
    for (j, &centre) in parallel_grid.y.iter().enumerate() {
        assert_eq!(parallel_grid.at(0, j), None);
        for (i, &width) in parallel_grid.x.iter().enumerate() {
            let prior = CauchyPrior {
                location: centre,
                scale: width,
                range: (None, None),
            }
            .into();
            assert_eq!(
                bits(parallel_grid.at(i, j)),
                bits(direct_bf10(model.likelihood, prior, model.null))
            );
        }
    }
}

#[test]
fn enormous_step_counts_are_rejected_before_allocation() {
    let model = default_model();
    let scale = ParamRange::new(PriorParam::Scale, 0.0, 2.0, usize::MAX);
    let location = ParamRange::new(PriorParam::Location, -1.0, 1.0, usize::MAX);
    assert!(matches!(
        sweep(&model, &scale),
        Err(RobustnessError::TooManyPoints(_))
    ));
    assert!(matches!(
        grid(&model, &scale, &location),
        Err(RobustnessError::TooManyPoints(_))
    ));
}

#[test]
fn sweep_limit_counts_the_original_only_when_inserted() {
    use robustness::MAX_POINTS;
    let mut model = Comparison {
        likelihood: NormalLikelihood::new(0.0, 1.0).unwrap().into(),
        alternative: point_null(),
        null: point_null(),
    };
    let range = ParamRange::new(PriorParam::Point, 0.0, 1.0, MAX_POINTS - 1);
    let result = sweep(&model, &range).unwrap();
    assert_eq!(result.values().len(), MAX_POINTS);
    assert_eq!(result.original(), Some(0));

    model.alternative = PointPrior::new(0.5).unwrap().into();
    assert!(matches!(sweep(&model, &range),
        Err(RobustnessError::TooManyPoints(count)) if count == MAX_POINTS + 1));
}

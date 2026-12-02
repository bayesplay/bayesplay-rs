//! Bayes factors at equally spaced values of one or two parameters of the
//! alternative prior.

use bayesplay::prelude::*;

use crate::regions::{Cutoff, Region, Support, join};
use crate::{PriorParam, RobustnessError};

/// The most priors one call will test.
pub const MAX_POINTS: usize = 100_000;

/// The data and the two hypotheses a Bayes factor compares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    pub likelihood: Likelihood,
    /// The prior under H1. Its parameters are the ones that are varied.
    pub alternative: Prior,
    /// The prior under H0.
    pub null: Prior,
}

impl Comparison {
    /// BF10 for the comparison as it stands, or `None` when it can't be
    /// computed.
    pub fn bf10(&self) -> Option<f64> {
        let batch = BayesFactorBatch::new(self.likelihood, self.null).ok()?;
        evaluate_run(&batch, &[Some(self.alternative)])
            .next()
            .flatten()
    }
}

/// A parameter of the alternative prior and the range to vary it over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamRange {
    pub param: PriorParam,
    pub lower: f64,
    pub upper: f64,
    /// How many equal steps the range is divided into. The values tested are
    /// the ends of the steps, so there is one more value than there are steps.
    pub steps: usize,
}

impl ParamRange {
    pub fn new(param: PriorParam, lower: f64, upper: f64, steps: usize) -> Self {
        ParamRange {
            param,
            lower,
            upper,
            steps,
        }
    }

    /// Equally spaced values from one end of the range to the other, both
    /// included.
    pub fn values(&self) -> Vec<f64> {
        let ParamRange {
            lower,
            upper,
            steps,
            ..
        } = *self;
        (0..=steps)
            .map(|i| {
                if i == 0 {
                    return lower;
                }
                if i == steps {
                    return upper;
                }
                let offset = (upper - lower) * i as f64;
                if offset.is_finite() {
                    lower + offset / steps as f64
                } else {
                    let fraction = i as f64 / steps as f64;
                    lower * (1.0 - fraction) + upper * fraction
                }
            })
            .collect()
    }

    /// Checks the range, and returns the alternative's own value of the
    /// parameter. That is `None` for a range limit that isn't set, or is
    /// infinite: a prior without limits has no place within a range of them.
    fn own_value(&self, alternative: &Prior) -> Result<Option<f64>, RobustnessError> {
        let ParamRange {
            param,
            lower,
            upper,
            steps,
        } = *self;
        let own = param.get(alternative)?.filter(|own| own.is_finite());
        if !lower.is_finite() || !upper.is_finite() {
            return Err(RobustnessError::NonFiniteRange(param));
        }
        if lower >= upper {
            return Err(RobustnessError::EmptyRange(param));
        }
        if steps == 0 {
            return Err(RobustnessError::NoSteps(param));
        }
        if let Some(value) = own
            && (value < lower || value > upper)
        {
            return Err(RobustnessError::OriginalOutsideRange {
                param,
                lower,
                upper,
                value,
            });
        }
        Ok(own)
    }
}

/// The Bayes factor at each value of one parameter. See [`sweep`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sweep {
    param: PriorParam,
    values: Vec<f64>,
    bf10: Vec<Option<f64>>,
    original: Option<usize>,
}

/// Conclusions for a sweep at one cutoff.
pub struct SweepSummary {
    pub support: Vec<Option<Support>>,
    pub regions: Vec<Region>,
    /// The classified region containing the original parameter value, if any.
    pub robust: Option<Region>,
}

impl Sweep {
    /// The parameter varied in this sweep.
    pub fn param(&self) -> PriorParam {
        self.param
    }
    /// The tested values, in increasing order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// One Bayes factor per tested value, with a gap for failed evaluations.
    pub fn bf10(&self) -> &[Option<f64>] {
        &self.bf10
    }
    /// The index of the original parameter value, when present.
    pub fn original(&self) -> Option<usize> {
        self.original
    }

    /// Transfers the sampled values and their corresponding Bayes factors.
    pub fn into_samples(self) -> (Vec<f64>, Vec<Option<f64>>) {
        (self.values, self.bf10)
    }

    /// Classifies the samples at one cutoff and groups them into regions.
    pub fn summary(&self, cutoff: Cutoff) -> SweepSummary {
        let support = self.support(cutoff);
        let regions = join(&self.values, &support);
        let robust = self.original.and_then(|index| {
            let value = self.values[index];
            regions
                .iter()
                .copied()
                .find(|r| r.support.is_some() && r.from <= value && value <= r.to)
        });
        SweepSummary {
            support,
            regions,
            robust,
        }
    }

    /// The conclusion at each value.
    pub fn support(&self, cutoff: Cutoff) -> Vec<Option<Support>> {
        cutoff.supports(&self.bf10)
    }

    /// Neighbouring values that support the same conclusion, joined into
    /// regions. Together the regions cover every value tested.
    ///
    /// A region's ends are tested values. `bfrr()` in the R package does the
    /// same: it draws each tested value as a band one step wide, and doesn't
    /// look for where between two values the conclusion changes.
    pub fn regions(&self, cutoff: Cutoff) -> Vec<Region> {
        join(&self.values, &self.support(cutoff))
    }

    /// The tested values around the alternative's own over which its
    /// conclusion holds. `None` when the alternative's own value wasn't
    /// tested, or its Bayes factor could not be computed.
    pub fn robust_range(&self, cutoff: Cutoff) -> Option<(f64, f64)> {
        self.summary(cutoff)
            .robust
            .map(|region| (region.from, region.to))
    }
}

/// The Bayes factor for every pairing of the values of two parameters. See
/// [`grid`].
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub x_param: PriorParam,
    pub y_param: PriorParam,
    /// The values of the first parameter, in increasing order.
    pub x: Vec<f64>,
    /// The values of the second parameter, in increasing order.
    pub y: Vec<f64>,
    /// BF10 for each pairing, or `None` where it could not be computed. The
    /// pairings are in rows: every value of `x` for the lowest `y`, then for
    /// the next. The pairing of `x[i]` and `y[j]` is at `j * x.len() + i`.
    pub bf10: Vec<Option<f64>>,
}

impl Grid {
    /// BF10 for the pairing of `x[i]` and `y[j]`.
    pub fn at(&self, i: usize, j: usize) -> Option<f64> {
        if i >= self.x.len() || j >= self.y.len() {
            return None;
        }
        self.bf10.get(j * self.x.len() + i).copied().flatten()
    }

    /// The conclusion for each pairing, in the same order as `bf10`.
    pub fn support(&self, cutoff: Cutoff) -> Vec<Option<Support>> {
        cutoff.supports(&self.bf10)
    }
}

/// The Bayes factor at equally spaced values of one parameter of the
/// alternative prior, with the rest of the comparison as it is.
///
/// The alternative's own value is tested too, so that its conclusion has a
/// place among the others. It is added when it lies strictly inside the range
/// and isn't already one of the equally spaced values, so it is never tested
/// twice.
///
/// A value that makes no prior, such as an `sd` of zero, gives `None` for that
/// value and the rest are still computed. A request that can't be carried out
/// at all is an error: a parameter the prior doesn't have, a range that isn't
/// one, a range that leaves out the alternative's own value, or a null model
/// that can't be evaluated.
///
/// ```
/// use bayesplay::prelude::*;
/// use robustness::{Comparison, Cutoff, ParamRange, PriorParam, sweep};
///
/// // The example from the R package's robustness vignette.
/// let comparison = Comparison {
///     likelihood: StudentTLikelihood::new(5.0, 11.0, 12.0).unwrap().into(),
///     alternative: NormalPrior::new(0.0, 15.0, (None, None)).unwrap().into(),
///     null: PointPrior::new(0.0).unwrap().into(),
/// };
/// let result = sweep(&comparison, &ParamRange::new(PriorParam::Sd, 1.0, 50.0, 100)).unwrap();
///
/// // 101 equally spaced values, and the alternative's own sd of 15.
/// assert_eq!(result.values().len(), 102);
/// let own = result.original().unwrap();
/// assert_eq!(result.values()[own], 15.0);
/// assert!((result.bf10()[own].unwrap() - 0.6369).abs() < 1e-4);
///
/// // That is inconclusive, and stays so for every sd from 1 to 35.3.
/// let (lower, upper) = result.robust_range(Cutoff::default()).unwrap();
/// assert_eq!(lower, 1.0);
/// assert!((upper - 35.3).abs() < 1e-9);
/// ```
pub fn sweep(comparison: &Comparison, vary: &ParamRange) -> Result<Sweep, RobustnessError> {
    let own = vary.own_value(&comparison.alternative)?;
    check_size(vary.steps.saturating_add(1))?;
    let batch = BayesFactorBatch::new(comparison.likelihood, comparison.null)?;

    let mut values = vary.values();
    let original = if let Some(own) = own {
        let index = values.partition_point(|value| *value < own);
        if values.get(index) != Some(&own) {
            check_size(values.len() + 1)?;
            values.insert(index, own);
        }
        Some(index)
    } else {
        None
    };

    let alternatives: Vec<_> = values
        .iter()
        .map(|&value| vary.param.set(&comparison.alternative, value).ok())
        .collect();
    let bf10 = bayes_factors(&batch, &alternatives);

    Ok(Sweep {
        param: vary.param,
        values,
        bf10,
        original,
    })
}

/// The Bayes factor for every pairing of equally spaced values of two
/// parameters of the alternative prior, with the rest of the comparison as it
/// is.
///
/// Only the equally spaced values are tested: the alternative's own values are
/// not added to the grid, though both must lie within their ranges. Failures
/// and errors are as for [`sweep`].
///
/// ```
/// use bayesplay::prelude::*;
/// use robustness::{Comparison, ParamRange, PriorParam, grid};
///
/// let comparison = Comparison {
///     likelihood: NoncentralDLikelihood::new(0.2, 50.0).unwrap().into(),
///     alternative: CauchyPrior::new(0.0, 1.0, (None, None)).unwrap().into(),
///     null: PointPrior::new(0.0).unwrap().into(),
/// };
/// let result = grid(
///     &comparison,
///     &ParamRange::new(PriorParam::Scale, 0.1, 2.0, 4),
///     &ParamRange::new(PriorParam::Location, -1.0, 1.0, 4),
/// )
/// .unwrap();
///
/// assert_eq!(result.bf10.len(), 5 * 5);
/// // The last scale with the middle location: cauchy(0, 2).
/// assert_eq!((result.x[4], result.y[2]), (2.0, 0.0));
/// assert!(result.at(4, 2).unwrap() < 1.0 / 3.0);
/// ```
pub fn grid(
    comparison: &Comparison,
    x: &ParamRange,
    y: &ParamRange,
) -> Result<Grid, RobustnessError> {
    if x.param == y.param {
        return Err(RobustnessError::DuplicateParameter(x.param));
    }
    x.own_value(&comparison.alternative)?;
    y.own_value(&comparison.alternative)?;
    check_size(
        x.steps
            .saturating_add(1)
            .saturating_mul(y.steps.saturating_add(1)),
    )?;
    let batch = BayesFactorBatch::new(comparison.likelihood, comparison.null)?;

    let xs = x.values();
    let ys = y.values();
    let mut alternatives = Vec::with_capacity(xs.len() * ys.len());
    for &y_value in &ys {
        let row = y.param.set(&comparison.alternative, y_value).ok();
        for &x_value in &xs {
            alternatives.push(row.and_then(|row| x.param.set(&row, x_value).ok()));
        }
    }
    let bf10s = bayes_factors(&batch, &alternatives);

    Ok(Grid {
        x_param: x.param,
        y_param: y.param,
        x: xs,
        y: ys,
        bf10: bf10s,
    })
}

fn check_size(points: usize) -> Result<(), RobustnessError> {
    if points > MAX_POINTS {
        return Err(RobustnessError::TooManyPoints(points));
    }
    Ok(())
}

fn evaluate_run<'a>(
    batch: &BayesFactorBatch,
    alternatives: &'a [Option<Prior>],
) -> impl Iterator<Item = Option<f64>> + 'a {
    let null = batch.null_marginal();
    batch.marginals(alternatives).map(move |alternative| {
        let bf = alternative? / null;
        bf.is_finite().then_some(bf)
    })
}

fn bayes_factors(batch: &BayesFactorBatch, alternatives: &[Option<Prior>]) -> Vec<Option<f64>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;

        // Keep short runs serial so each worker can reuse quadrature nodes.
        let run_len = alternatives
            .len()
            .div_ceil(rayon::current_num_threads())
            .max(128);
        if alternatives.len() > run_len {
            return alternatives
                .par_chunks(run_len)
                .flat_map_iter(|run| evaluate_run(batch, run))
                .collect();
        }
    }
    evaluate_run(batch, alternatives).collect()
}

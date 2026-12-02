//! # Robustness regions
//!
//! How a Bayes factor, and the conclusion drawn from it, change as the
//! parameters of the alternative prior are varied. This follows `bfrr()` in
//! the [bayesplay R package](https://github.com/bayesplay/bayesplay).
//!
//! A [`Comparison`] is the data and the two priors a Bayes factor compares.
//! [`sweep`] varies one parameter of its alternative prior over a
//! [`ParamRange`], and [`grid`] varies two together. Each returns the Bayes
//! factor at every value, with `None` where a value makes no prior.
//!
//! Every Bayes factor is identical to one computed singly, as the ratio of two
//! `Model::integral` results. Each request computes the null marginal once
//! and reuses log-likelihood evaluations across alternative priors when
//! quadrature visits the same parameter value.
//!
//! A [`Cutoff`] turns Bayes factors into conclusions. [`Sweep::regions`] joins
//! neighbouring values that reach the same conclusion, and
//! [`Sweep::robust_range`] is the region around the alternative's own value:
//! how far the prior can move before the conclusion changes.
//!
//! ```
//! use bayesplay::prelude::*;
//! use robustness::{Comparison, Cutoff, ParamRange, PriorParam, Support, sweep};
//!
//! let comparison = Comparison {
//!     likelihood: StudentTLikelihood::new(5.0, 11.0, 12.0).unwrap().into(),
//!     alternative: NormalPrior::new(0.0, 15.0, (None, None)).unwrap().into(),
//!     null: PointPrior::new(0.0).unwrap().into(),
//! };
//!
//! // Vary the prior's sd from 1 to 50 in 100 steps.
//! let result = sweep(&comparison, &ParamRange::new(PriorParam::Sd, 1.0, 50.0, 100)).unwrap();
//!
//! let regions = result.regions(Cutoff::default());
//! let conclusions: Vec<_> = regions.iter().map(|region| region.support).collect();
//! assert_eq!(conclusions, [Some(Support::Inconclusive), Some(Support::H0)]);
//! ```

mod param;
mod regions;
mod sweep;

use bayesplay::prelude::IntegralError;
use thiserror::Error;

pub use param::PriorParam;
pub use regions::{Cutoff, Region, Support};
pub use sweep::{Comparison, Grid, MAX_POINTS, ParamRange, Sweep, SweepSummary, grid, sweep};

/// Why a robustness analysis could not be run at all.
///
/// A single value that makes no prior is not an error: its Bayes factor is
/// `None` and the rest are computed.
#[derive(Debug, Error)]
pub enum RobustnessError {
    #[error("{0} is not the name of a prior parameter")]
    UnknownName(String),
    #[error("a {family} prior has no {param}")]
    UnknownParameter {
        param: PriorParam,
        family: &'static str,
    },
    #[error("the range for {0} needs a number at both ends")]
    NonFiniteRange(PriorParam),
    #[error("the range for {0} must run from a lower value to a higher one")]
    EmptyRange(PriorParam),
    #[error("the range for {0} needs at least one step")]
    NoSteps(PriorParam),
    #[error(
        "the range for {param} ({lower} to {upper}) must include the model's own {param} ({value})"
    )]
    OriginalOutsideRange {
        param: PriorParam,
        lower: f64,
        upper: f64,
        value: f64,
    },
    #[error("{0} can't be varied against itself")]
    DuplicateParameter(PriorParam),
    #[error("{0} priors is too many to test; the most is {MAX_POINTS}")]
    TooManyPoints(usize),
    #[error("the cutoff must be a positive number, not {0}")]
    InvalidCutoff(f64),
    #[error("the null model could not be evaluated: {0}")]
    Null(#[from] IntegralError),
}

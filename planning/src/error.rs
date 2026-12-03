use thiserror::Error;

/// Why a study could not be planned.
///
/// These are problems with what was asked for. A calculation that fails for
/// numerical reasons at one sample size, or in one world, is reported as `None`
/// in the result instead, so the rest of a plan is still returned.
#[derive(Error, Debug, Clone, PartialEq)]
pub enum PlanningError {
    #[error("the cutoff must be a finite Bayes factor of at least 1, not {0}")]
    InvalidCutoff(f64),
}

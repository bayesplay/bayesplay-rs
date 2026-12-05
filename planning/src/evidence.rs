//! What a Bayes factor is taken to show, and how often.

use serde::{Deserialize, Serialize};

use crate::error::PlanningError;

pub(crate) fn validate_cutoff(cutoff: f64) -> Result<(), PlanningError> {
    if !cutoff.is_finite() || cutoff < 1.0 {
        return Err(PlanningError::InvalidCutoff(cutoff));
    }
    Ok(())
}

/// Which hypothesis a Bayes factor is evidence for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Support {
    /// BF10 is at most the reciprocal of the cutoff.
    H0,
    /// BF10 is between the two cutoffs.
    #[serde(rename = "inconclusive")]
    Inconclusive,
    /// BF10 is at least the cutoff.
    H1,
}

impl Support {
    /// The conclusion a Bayes factor (BF10) leads to: evidence for H1 at or
    /// above the cutoff, for H0 at or below its reciprocal. An invalid cutoff
    /// yields inconclusive support. Use [`Self::try_of`] to report the error.
    ///
    /// ```
    /// use planning::Support;
    ///
    /// assert_eq!(Support::of(3.0, 3.0), Support::H1);
    /// assert_eq!(Support::of(1.0 / 3.0, 3.0), Support::H0);
    /// assert_eq!(Support::of(1.5, 3.0), Support::Inconclusive);
    /// // A Bayes factor that can't be computed is evidence for neither.
    /// assert_eq!(Support::of(f64::NAN, 3.0), Support::Inconclusive);
    /// ```
    pub fn of(bf10: f64, cutoff: f64) -> Support {
        Self::try_of(bf10, cutoff).unwrap_or(Self::Inconclusive)
    }

    /// Classify BF10, reporting an invalid planning cutoff to the caller.
    pub fn try_of(bf10: f64, cutoff: f64) -> Result<Self, PlanningError> {
        validate_cutoff(cutoff)?;
        if bf10 < 0.0 {
            return Ok(Self::Inconclusive);
        }
        Ok(Self::classify(bf10, cutoff.recip(), cutoff))
    }

    /// The same, from the logs of the Bayes factor and the cutoff.
    pub fn of_log(log_bf10: f64, log_cutoff: f64) -> Support {
        if !log_cutoff.is_finite() || log_cutoff < 0.0 {
            return Self::Inconclusive;
        }
        Self::classify(log_bf10, -log_cutoff, log_cutoff)
    }

    fn classify(value: f64, lower: f64, upper: f64) -> Support {
        if value >= upper {
            Support::H1
        } else if value <= lower {
            Support::H0
        } else {
            Support::Inconclusive
        }
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_boundaries_are_inclusive() {
        for cutoff in [4_f64, 10.0] {
            assert_eq!(Support::of(cutoff, cutoff), Support::H1);
            assert_eq!(Support::of(cutoff.recip(), cutoff), Support::H0);
            assert_eq!(Support::of(1.0, cutoff), Support::Inconclusive);
            assert_eq!(Support::of_log(-cutoff.ln(), cutoff.ln()), Support::H0);
            assert_eq!(Support::of_log(cutoff.ln(), cutoff.ln()), Support::H1);
        }
        assert_eq!(Support::of(1.0, 1.0), Support::H1);
        assert_eq!(Support::of_log(0.0, 0.0), Support::H1);
        assert_eq!(Support::of(f64::NAN, 4.0), Support::Inconclusive);
    }

    #[test]
    fn rejects_invalid_cutoffs() {
        for cutoff in [0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Support::try_of(2.0, cutoff),
                Err(PlanningError::InvalidCutoff(_))
            ));
        }
    }

}

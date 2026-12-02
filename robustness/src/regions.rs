//! Turning Bayes factors into conclusions, and joining neighbouring values
//! that reach the same conclusion into regions.

use serde::{Deserialize, Serialize};

use crate::RobustnessError;

/// Which hypothesis a Bayes factor is evidence for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Support {
    H0,
    #[serde(rename = "inconclusive")]
    Inconclusive,
    H1,
}

/// The Bayes factor that counts as evidence for H1. Its reciprocal counts as
/// evidence for H0, and anything between is inconclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cutoff(f64);

impl Cutoff {
    /// A cutoff must be a positive number. One below 1 is read as its
    /// reciprocal, as `bfrr()` in the R package reads it, so 1/3 means 3.
    pub fn new(value: f64) -> Result<Self, RobustnessError> {
        if !value.is_finite() || value <= 0.0 {
            return Err(RobustnessError::InvalidCutoff(value));
        }
        Ok(Cutoff(if value < 1.0 { 1.0 / value } else { value }))
    }

    pub fn value(self) -> f64 {
        self.0
    }

    /// What a Bayes factor is evidence for. A Bayes factor equal to the
    /// cutoff, or to its reciprocal, counts as evidence.
    pub fn support(self, bf10: f64) -> Support {
        if bf10 >= self.0 {
            Support::H1
        } else if bf10 <= 1.0 / self.0 {
            Support::H0
        } else {
            Support::Inconclusive
        }
    }

    /// The conclusion at each Bayes factor, with `None` where there is none.
    pub fn supports(self, bf10: &[Option<f64>]) -> Vec<Option<Support>> {
        bf10.iter()
            .map(|bf| bf.map(|bf| self.support(bf)))
            .collect()
    }
}

impl Default for Cutoff {
    /// A Bayes factor of 3.
    fn default() -> Self {
        Cutoff(3.0)
    }
}

/// A run of neighbouring values that all support the same conclusion.
///
/// A region runs from the first tested value in it to the last. The conclusion
/// changes somewhere between the last value of one region and the first value
/// of the next, and where exactly is not known.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Region {
    /// `None` when the Bayes factor could not be computed for these values.
    pub support: Option<Support>,
    pub from: f64,
    pub to: f64,
}

/// Joins neighbouring values with the same conclusion into regions.
///
/// `values` and `support` are in step: one conclusion for each value, with the
/// values in increasing order.
pub(crate) fn join(values: &[f64], support: &[Option<Support>]) -> Vec<Region> {
    let mut regions: Vec<Region> = Vec::new();
    for (&value, &support) in values.iter().zip(support) {
        match regions.last_mut() {
            Some(last) if last.support == support => last.to = value,
            _ => regions.push(Region {
                support,
                from: value,
                to: value,
            }),
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bayes_factor_is_evidence_at_or_beyond_the_cutoff() {
        let cutoff = Cutoff::default();
        assert_eq!(cutoff.support(3.0), Support::H1);
        assert_eq!(cutoff.support(1.0 / 3.0), Support::H0);
        assert_eq!(cutoff.support(2.99), Support::Inconclusive);
        assert_eq!(cutoff.support(0.34), Support::Inconclusive);
        assert_eq!(
            Cutoff::new(10.0).unwrap().support(5.0),
            Support::Inconclusive
        );
    }

    #[test]
    fn a_cutoff_below_one_is_its_reciprocal() {
        assert_eq!(Cutoff::new(0.1).unwrap().value(), 10.0);
        assert_eq!(Cutoff::new(1.0).unwrap().value(), 1.0);
        for invalid in [0.0, -3.0, f64::NAN, f64::INFINITY] {
            assert!(Cutoff::new(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn regions_are_contiguous_and_cover_every_value() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bf10 = [Some(5.0), Some(4.0), Some(1.0), None, None, Some(0.1)];
        let regions = join(&values, &Cutoff::default().supports(&bf10));
        let expected = [
            (Some(Support::H1), 1.0, 2.0),
            (Some(Support::Inconclusive), 3.0, 3.0),
            (None, 4.0, 5.0),
            (Some(Support::H0), 6.0, 6.0),
        ];
        assert_eq!(regions.len(), expected.len());
        for (region, (support, from, to)) in regions.iter().zip(expected) {
            assert_eq!(
                (region.support, region.from, region.to),
                (support, from, to)
            );
        }
    }

    #[test]
    fn support_is_spelt_as_the_app_spells_it() {
        let spelt = |support: Support| serde_json::to_string(&support).unwrap();
        assert_eq!(spelt(Support::H0), r#""H0""#);
        assert_eq!(spelt(Support::Inconclusive), r#""inconclusive""#);
        assert_eq!(spelt(Support::H1), r#""H1""#);
    }
}

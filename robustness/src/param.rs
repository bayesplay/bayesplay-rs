//! Naming one parameter of a prior, reading it, and setting it.

use std::fmt;
use std::str::FromStr;

use bayesplay::prelude::*;

use crate::RobustnessError;

/// A numeric parameter of a prior, any of which can be varied.
///
/// Which parameters a prior has depends on its family:
///
/// | Family | Parameters |
/// |---|---|
/// | normal | `mean`, `sd`, `ll`, `ul` |
/// | cauchy | `location`, `scale`, `ll`, `ul` |
/// | student_t | `mean`, `sd`, `df`, `ll`, `ul` |
/// | beta | `alpha`, `beta`, `ll`, `ul` |
/// | beta_prime | `alpha`, `ll`, `ul` |
/// | uniform | `min`, `max` |
/// | point | `point` |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PriorParam {
    Location,
    Scale,
    Mean,
    Sd,
    Df,
    Alpha,
    Beta,
    Min,
    Max,
    Point,
    /// The lower range limit.
    Ll,
    /// The upper range limit.
    Ul,
}

impl PriorParam {
    /// Every parameter, of every family.
    pub const ALL: [PriorParam; 12] = [
        PriorParam::Location,
        PriorParam::Scale,
        PriorParam::Mean,
        PriorParam::Sd,
        PriorParam::Df,
        PriorParam::Alpha,
        PriorParam::Beta,
        PriorParam::Min,
        PriorParam::Max,
        PriorParam::Point,
        PriorParam::Ll,
        PriorParam::Ul,
    ];

    /// The parameter's name, as the R package and the JSON interface spell it.
    pub const fn name(self) -> &'static str {
        match self {
            PriorParam::Location => "location",
            PriorParam::Scale => "scale",
            PriorParam::Mean => "mean",
            PriorParam::Sd => "sd",
            PriorParam::Df => "df",
            PriorParam::Alpha => "alpha",
            PriorParam::Beta => "beta",
            PriorParam::Min => "min",
            PriorParam::Max => "max",
            PriorParam::Point => "point",
            PriorParam::Ll => "ll",
            PriorParam::Ul => "ul",
        }
    }

    /// The parameter's value in `prior`.
    ///
    /// `Ok(None)` is a range limit that has not been set. A parameter the
    /// prior's family doesn't have is an error.
    ///
    /// ```
    /// use bayesplay::prelude::*;
    /// use robustness::PriorParam;
    ///
    /// let prior: Prior = CauchyPrior::new(0.0, 0.707, (Some(0.0), None)).unwrap().into();
    /// assert_eq!(PriorParam::Scale.get(&prior).unwrap(), Some(0.707));
    /// assert_eq!(PriorParam::Ll.get(&prior).unwrap(), Some(0.0));
    /// assert_eq!(PriorParam::Ul.get(&prior).unwrap(), None);
    /// assert!(PriorParam::Sd.get(&prior).is_err());
    /// ```
    pub fn get(self, prior: &Prior) -> Result<Option<f64>, RobustnessError> {
        let mut prior = *prior;
        if let Some(field) = field(&mut prior, self) {
            return Ok(Some(*field));
        }
        match (self, has_limits(&prior)) {
            (PriorParam::Ll, true) => Ok(prior.range().0),
            (PriorParam::Ul, true) => Ok(prior.range().1),
            _ => Err(self.unknown(&prior)),
        }
    }

    /// A copy of `prior` with this parameter set to `value`.
    ///
    /// The value isn't checked: the result can be a prior that fails to
    /// validate, such as one with a negative `sd`. A parameter the prior's
    /// family doesn't have is an error.
    ///
    /// ```
    /// use bayesplay::prelude::*;
    /// use robustness::PriorParam;
    ///
    /// let prior: Prior = NormalPrior::new(0.0, 15.0, (None, None)).unwrap().into();
    /// let wider = PriorParam::Sd.set(&prior, 30.0).unwrap();
    /// assert_eq!(wider, NormalPrior::new(0.0, 30.0, (None, None)).unwrap().into());
    /// ```
    pub fn set(self, prior: &Prior, value: f64) -> Result<Prior, RobustnessError> {
        let mut changed = *prior;
        if let Some(field) = field(&mut changed, self) {
            *field = value;
            return Ok(changed);
        }
        let (ll, ul) = prior.range();
        let range = match self {
            PriorParam::Ll => (Some(value), ul),
            PriorParam::Ul => (ll, Some(value)),
            _ => return Err(self.unknown(prior)),
        };
        with_limits(prior, range).ok_or_else(|| self.unknown(prior))
    }

    fn unknown(self, prior: &Prior) -> RobustnessError {
        RobustnessError::UnknownParameter {
            param: self,
            family: family_name(prior),
        }
    }
}

impl fmt::Display for PriorParam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for PriorParam {
    type Err = RobustnessError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        PriorParam::ALL
            .into_iter()
            .find(|param| param.name() == name)
            .ok_or_else(|| RobustnessError::UnknownName(name.to_string()))
    }
}

/// The family's own parameters, which are all plain fields. Range limits are
/// not: see `with_limits`.
fn field(prior: &mut Prior, param: PriorParam) -> Option<&mut f64> {
    use PriorParam::*;
    Some(match (prior, param) {
        (Prior::Normal(p), Mean) => &mut p.mean,
        (Prior::Normal(p), Sd) => &mut p.sd,
        (Prior::Cauchy(p), Location) => &mut p.location,
        (Prior::Cauchy(p), Scale) => &mut p.scale,
        (Prior::StudentT(p), Mean) => &mut p.mean,
        (Prior::StudentT(p), Sd) => &mut p.sd,
        (Prior::StudentT(p), Df) => &mut p.df,
        (Prior::Beta(p), Alpha) => &mut p.alpha,
        (Prior::Beta(p), Beta) => &mut p.beta,
        (Prior::BetaPrime(p), Alpha) => &mut p.alpha,
        (Prior::Uniform(p), Min) => &mut p.min,
        (Prior::Uniform(p), Max) => &mut p.max,
        (Prior::Point(p), Point) => &mut p.point,
        _ => return None,
    })
}

/// Whether the family takes range limits. A uniform's `min` and `max` and a
/// point's `point` are its parameters, not limits on it.
fn has_limits(prior: &Prior) -> bool {
    !matches!(prior, Prior::Uniform(_) | Prior::Point(_))
}

fn with_limits(prior: &Prior, range: (Option<f64>, Option<f64>)) -> Option<Prior> {
    Some(match *prior {
        Prior::Normal(p) => NormalPrior { range, ..p }.into(),
        Prior::Cauchy(p) => CauchyPrior { range, ..p }.into(),
        Prior::StudentT(p) => StudentTPrior { range, ..p }.into(),
        Prior::Beta(p) => BetaPrior { range, ..p }.into(),
        Prior::BetaPrime(p) => BetaPrimePrior { range, ..p }.into(),
        Prior::Uniform(_) | Prior::Point(_) => return None,
    })
}

fn family_name(prior: &Prior) -> &'static str {
    match prior {
        Prior::Normal(_) => "normal",
        Prior::Cauchy(_) => "cauchy",
        Prior::StudentT(_) => "student_t",
        Prior::Beta(_) => "beta",
        Prior::BetaPrime(_) => "beta_prime",
        Prior::Uniform(_) => "uniform",
        Prior::Point(_) => "point",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(prior: &Prior) -> Vec<&'static str> {
        PriorParam::ALL
            .into_iter()
            .filter(|param| param.get(prior).is_ok())
            .map(PriorParam::name)
            .collect()
    }

    #[test]
    fn each_family_has_its_own_parameters() {
        let cases: [(Prior, &[&str]); 7] = [
            (
                NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into(),
                &["mean", "sd", "ll", "ul"],
            ),
            (
                CauchyPrior::new(0.0, 1.0, (None, None)).unwrap().into(),
                &["location", "scale", "ll", "ul"],
            ),
            (
                StudentTPrior::new(0.0, 1.0, 3.0, (None, None))
                    .unwrap()
                    .into(),
                &["mean", "sd", "df", "ll", "ul"],
            ),
            (
                BetaPrior::new(1.0, 1.0, (None, None)).unwrap().into(),
                &["alpha", "beta", "ll", "ul"],
            ),
            (
                BetaPrimePrior::new(1.0, (None, None)).unwrap().into(),
                &["alpha", "ll", "ul"],
            ),
            (UniformPrior::new(0.0, 1.0).unwrap().into(), &["min", "max"]),
            (PointPrior::new(0.0).unwrap().into(), &["point"]),
        ];
        for (prior, expected) in cases {
            assert_eq!(params(&prior), expected, "{prior:?}");
        }
    }

    #[test]
    fn setting_a_parameter_changes_only_that_parameter() {
        let prior: Prior = StudentTPrior::new(1.0, 2.0, 3.0, (Some(-4.0), None))
            .unwrap()
            .into();
        for name in params(&prior) {
            let param: PriorParam = name.parse().unwrap();
            let changed = param.set(&prior, 9.0).unwrap();
            for other in params(&prior) {
                let other: PriorParam = other.parse().unwrap();
                let expected = if other == param {
                    Some(9.0)
                } else {
                    other.get(&prior).unwrap()
                };
                assert_eq!(
                    other.get(&changed).unwrap(),
                    expected,
                    "{param} then {other}"
                );
            }
        }
    }

    #[test]
    fn range_limits_can_be_set_on_a_prior_without_them() {
        let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
        let half = PriorParam::Ll.set(&prior, 0.0).unwrap();
        assert_eq!(
            half,
            NormalPrior::new(0.0, 1.0, (Some(0.0), None))
                .unwrap()
                .into()
        );
    }

    #[test]
    fn unknown_parameters_are_errors() {
        let prior: Prior = UniformPrior::new(0.0, 1.0).unwrap().into();
        let error = PriorParam::Ll.set(&prior, 0.5).unwrap_err();
        assert_eq!(error.to_string(), "a uniform prior has no ll");
        assert!("shape1".parse::<PriorParam>().is_err());
    }
}

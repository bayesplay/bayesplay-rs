//! JSON requests and responses for robustness analyses.

use crate::{InterfaceError, LikelihoodInterface, ParameterName, PriorInterface};
use robustness::{Comparison, Cutoff, ParamRange, PriorParam, Region, Support};
use serde::{Deserialize, Serialize};

impl TryFrom<ParameterName> for PriorParam {
    type Error = InterfaceError;
    fn try_from(name: ParameterName) -> Result<Self, Self::Error> {
        match name {
            ParameterName::Location => Ok(PriorParam::Location),
            ParameterName::Scale => Ok(PriorParam::Scale),
            ParameterName::Mean => Ok(PriorParam::Mean),
            ParameterName::Sd => Ok(PriorParam::Sd),
            ParameterName::Df => Ok(PriorParam::Df),
            ParameterName::Alpha => Ok(PriorParam::Alpha),
            ParameterName::Beta => Ok(PriorParam::Beta),
            ParameterName::Min => Ok(PriorParam::Min),
            ParameterName::Max => Ok(PriorParam::Max),
            ParameterName::Point => Ok(PriorParam::Point),
            ParameterName::LL => Ok(PriorParam::Ll),
            ParameterName::UL => Ok(PriorParam::Ul),
            other => Err(InterfaceError::NotAPriorParameter(other)),
        }
    }
}

/// How many steps a range is divided into when one parameter is varied and
/// `steps` is left out.
pub const DEFAULT_SWEEP_STEPS: usize = 100;
/// How many steps each range is divided into when two parameters are varied
/// together and `steps` is left out.
pub const DEFAULT_GRID_STEPS: usize = 32;

#[derive(Debug, PartialEq, Deserialize, Clone, Copy)]
/// A parameter of the alternative prior and the range to vary it over.
pub struct VaryInterface {
    /// The name of the parameter, as in the prior's own `params`.
    pub name: ParameterName,
    /// The lowest value to test.
    pub lower: f64,
    /// The highest value to test.
    pub upper: f64,
    /// (optional) How many equal steps to divide the range into. One more
    /// value is tested than there are steps. The default is 100 for one
    /// parameter and 32 for each of two.
    #[serde(default)]
    pub steps: Option<usize>,
}

impl VaryInterface {
    fn range(&self, default_steps: usize) -> Result<ParamRange, InterfaceError> {
        Ok(ParamRange::new(
            self.name.try_into()?,
            self.lower,
            self.upper,
            self.steps.unwrap_or(default_steps),
        ))
    }
}

#[derive(Debug, PartialEq, Deserialize, Clone)]
/// ## Robustness JSON interface
///
/// External interface for a robustness analysis: the Bayes factor at each of
/// a range of values of one parameter of the alternative prior, or of two
/// parameters varied together. One call computes them all.
///
/// ```
/// # use interface::{robustness, RobustnessInterface, RobustnessOutput};
/// # fn main() {
/// // The example from the R package's robustness vignette.
/// let json_string = r#"
///   {
///     "likelihood": {
///       "family": "student_t",
///       "params": [
///         { "name": "mean", "value": 5 },
///         { "name": "sd", "value": 11 },
///         { "name": "df", "value": 12 }
///       ]
///     },
///     "alternative": {
///       "family": "normal",
///       "params": [
///         { "name": "mean", "value": 0 },
///         { "name": "sd", "value": 15 }
///       ]
///     },
///     "null": {
///       "family": "point",
///       "params": [{ "name": "point", "value": 0 }]
///     },
///     "vary": [{ "name": "sd", "lower": 1, "upper": 50, "steps": 5 }],
///     "cutoff": 3
///   }
/// "#;
///
/// let request: RobustnessInterface = serde_json::from_str(json_string)
///     .expect("Could not parse robustness interface");
/// let output = robustness(request).expect("Could not run the analysis");
///
/// // Six equally spaced values and the prior's own sd of 15, at index 2.
/// let RobustnessOutput::Sweep(sweep) = &output else { panic!("one parameter was varied") };
/// assert_eq!(sweep.x, [1.0, 10.8, 15.0, 20.6, 30.4, 40.2, 50.0]);
/// assert_eq!(sweep.original, Some(2));
///
/// let json = serde_json::to_value(&output).unwrap();
/// assert_eq!(
///     json["support"],
///     serde_json::json!([
///         "inconclusive", "inconclusive", "inconclusive", "inconclusive",
///         "inconclusive", "H0", "H0"
///     ])
/// );
/// assert_eq!(
///     json["regions"],
///     serde_json::json!([
///         { "support": "inconclusive", "from": 1.0, "to": 30.4 },
///         { "support": "H0", "from": 40.2, "to": 50.0 }
///     ])
/// );
/// assert_eq!(json["robust"], serde_json::json!({ "lower": 1.0, "upper": 30.4 }));
/// # }
/// ```
pub struct RobustnessInterface {
    /// The likelihood: see [LikelihoodInterface].
    pub likelihood: LikelihoodInterface,
    /// The alternative prior, whose parameters are varied: see
    /// [PriorInterface].
    pub alternative: PriorInterface,
    /// The null prior: see [PriorInterface].
    pub null: PriorInterface,
    /// ## The parameters to vary
    ///
    /// An array of one or two [VaryInterface]. With one, the output is a
    /// [SweepOutput]; with two, they are varied together and the output is a
    /// [GridOutput] with the first as `x` and the second as `y`.
    ///
    /// Any parameter of the alternative prior's family can be varied,
    /// including its range limits `ll` and `ul` where the family has them.
    /// Each range must include the alternative prior's own value of the
    /// parameter. A range of `ll` or `ul` for a prior without that limit has
    /// no such value to include.
    pub vary: Vec<VaryInterface>,
    /// (optional) The Bayes factor that counts as evidence for H1. Its
    /// reciprocal counts as evidence for H0. A value below 1 is read as its
    /// reciprocal. The default is 3.
    #[serde(default)]
    pub cutoff: Option<f64>,
}

#[derive(Debug, PartialEq, Serialize, Clone, Copy)]
/// The ends of a range of values.
pub struct RangeOutput {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, PartialEq, Serialize, Clone)]
/// The result of varying one parameter. `x`, `bf10` and `support` are in
/// step: one entry for each value tested.
pub struct SweepOutput {
    /// The values tested, in increasing order. They are the equally spaced
    /// values and, when it lies strictly between two of them, the alternative
    /// prior's own value.
    pub x: Vec<f64>,
    /// BF10 at each value, or `null` where it could not be computed, as for a
    /// value that makes no prior.
    pub bf10: Vec<Option<f64>>,
    /// What each Bayes factor is evidence for: `"H0"`, `"inconclusive"` or
    /// `"H1"`, or `null` where there is no Bayes factor.
    pub support: Vec<Option<Support>>,
    /// The index in `x` of the alternative prior's own value. `null` when it
    /// has none, as for a range limit that isn't set.
    pub original: Option<usize>,
    /// Neighbouring values with the same `support`, joined: each has
    /// `support`, `from` and `to`. A region's ends are tested values.
    pub regions: Vec<Region>,
    /// The region holding the alternative prior's own value: the tested
    /// values over which its conclusion holds. `null` when there is no
    /// `original` or its Bayes factor could not be computed.
    pub robust: Option<RangeOutput>,
}

#[derive(Debug, PartialEq, Serialize, Clone)]
/// The result of varying two parameters together.
pub struct GridOutput {
    /// The values of the first parameter, in increasing order.
    pub x: Vec<f64>,
    /// The values of the second parameter, in increasing order.
    pub y: Vec<f64>,
    /// BF10 for every pairing, or `null` where it could not be computed. The
    /// pairings are in rows: every `x` for the first `y`, then for the next.
    /// The pairing of `x[i]` and `y[j]` is at index `j * x.length + i`.
    pub bf10: Vec<Option<f64>>,
    /// What each Bayes factor is evidence for, in the same order as `bf10`.
    pub support: Vec<Option<Support>>,
}

#[derive(Debug, PartialEq, Serialize, Clone)]
#[serde(untagged)]
/// The result of a robustness analysis: a [SweepOutput] when one parameter
/// was varied and a [GridOutput] when two were. Only a grid has `y`.
pub enum RobustnessOutput {
    Sweep(SweepOutput),
    Grid(GridOutput),
}

/// Runs a robustness analysis.
///
/// A value that makes no prior gives `null` for that value. A request that
/// can't be carried out at all is an error: see [robustness::RobustnessError].
///
/// ```
/// use interface::{robustness, RobustnessInterface, RobustnessOutput};
///
/// let request: RobustnessInterface = serde_json::from_str(r#"
///   {
///     "likelihood": { "family": "noncentral_d", "params": [
///       { "name": "d", "value": 0.2 }, { "name": "n", "value": 50 }] },
///     "alternative": { "family": "cauchy", "params": [
///       { "name": "location", "value": 0 }, { "name": "scale", "value": 1 }] },
///     "null": { "family": "point", "params": [{ "name": "point", "value": 0 }] },
///     "vary": [
///       { "name": "scale", "lower": 0.1, "upper": 2 },
///       { "name": "location", "lower": -1, "upper": 1 }
///     ]
///   }
/// "#).unwrap();
///
/// let RobustnessOutput::Grid(grid) = robustness(request).unwrap() else {
///     panic!("two parameters were varied");
/// };
/// // 33 values of each parameter by default, in rows of the first.
/// assert_eq!((grid.x.len(), grid.y.len()), (33, 33));
/// assert_eq!(grid.bf10.len(), 33 * 33);
/// ```
pub fn robustness(request: RobustnessInterface) -> Result<RobustnessOutput, InterfaceError> {
    let cutoff = match request.cutoff {
        Some(cutoff) => Cutoff::new(cutoff)?,
        None => Cutoff::default(),
    };
    let comparison = Comparison {
        likelihood: request.likelihood.try_into()?,
        alternative: request.alternative.try_into()?,
        null: request.null.try_into()?,
    };
    match request.vary.as_slice() {
        [vary] => {
            let sweep: robustness::Sweep =
                robustness::sweep(&comparison, &vary.range(DEFAULT_SWEEP_STEPS)?)?;
            let summary = sweep.summary(cutoff);
            let original = sweep.original();
            let (x, bf10) = sweep.into_samples();
            Ok(RobustnessOutput::Sweep(SweepOutput {
                support: summary.support,
                regions: summary.regions,
                robust: summary.robust.map(|region| RangeOutput {
                    lower: region.from,
                    upper: region.to,
                }),
                original,
                x,
                bf10,
            }))
        }
        [x, y] => {
            let grid = robustness::grid(
                &comparison,
                &x.range(DEFAULT_GRID_STEPS)?,
                &y.range(DEFAULT_GRID_STEPS)?,
            )?;
            Ok(RobustnessOutput::Grid(GridOutput {
                support: grid.support(cutoff),
                x: grid.x,
                y: grid.y,
                bf10: grid.bf10,
            }))
        }
        other => Err(InterfaceError::VaryCount(other.len())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bayesplay::prelude::*;

    fn robustness_from_json(vary: &str) -> Result<RobustnessOutput, InterfaceError> {
        let json = format!(
            r#"{{
                "likelihood": {{"family":"normal","params":[{{"name":"mean","value":12}},{{"name":"se","value":4}}]}},
                "alternative": {{"family":"uniform","params":[{{"name":"min","value":10}},{{"name":"max","value":20}}]}},
                "null": {{"family":"point","params":[{{"name":"point","value":0}}]}},
                "vary": {vary}
            }}"#
        );
        robustness(serde_json::from_str(&json).expect("robustness JSON should deserialize"))
    }

    #[test]
    fn robustness_json_defaults_to_100_sweep_and_32_grid_steps() {
        let sweep = robustness_from_json(r#"[{"name":"min","lower":5,"upper":20}]"#).unwrap();
        let RobustnessOutput::Sweep(sweep) = sweep else {
            panic!("expected a sweep");
        };
        assert_eq!(sweep.x.len(), 102);
        assert_eq!(sweep.x[sweep.original.unwrap()], 10.0);

        let grid = robustness_from_json(
            r#"[{"name":"min","lower":5,"upper":20},{"name":"max","lower":10,"upper":40}]"#,
        )
        .unwrap();
        let RobustnessOutput::Grid(grid) = grid else {
            panic!("expected a grid");
        };
        assert_eq!(
            (grid.x.len(), grid.y.len(), grid.bf10.len()),
            (33, 33, 1089)
        );
        assert_eq!(grid.bf10[32], None);
        assert_eq!(grid.support[32], None);
    }

    #[test]
    fn beta_prime_alpha_sweep_matches_the_scalar_model_at_the_original() {
        let request: RobustnessInterface = serde_json::from_str(r#"{
            "likelihood":{"family":"variance_ratio","params":[{"name":"u","value":1.6},{"name":"df","value":9}]},
            "alternative":{"family":"beta_prime","params":[{"name":"alpha","value":0.5}]},
            "null":{"family":"point","params":[{"name":"point","value":1}]},
            "vary":[{"name":"alpha","lower":0,"upper":1,"steps":2}]
        }"#).unwrap();
        let likelihood = Likelihood::try_from(request.likelihood.clone()).unwrap();
        let alternative = Prior::try_from(request.alternative.clone()).unwrap();
        let null = Prior::try_from(request.null.clone()).unwrap();
        let expected = (likelihood * alternative).integral().unwrap()
            / (likelihood * null).integral().unwrap();
        let RobustnessOutput::Sweep(sweep) = robustness(request).unwrap() else {
            panic!("expected a sweep");
        };
        assert_eq!(sweep.bf10[0], None);
        assert_eq!(
            sweep.bf10[sweep.original.unwrap()].unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn robustness_json_keeps_zero_as_h0_evidence() {
        let request = serde_json::from_str(r#"{
            "likelihood":{"family":"binomial","params":[{"name":"successes","value":1},{"name":"trials","value":1}]},
            "alternative":{"family":"point","params":[{"name":"point","value":0.5}]},
            "null":{"family":"point","params":[{"name":"point","value":0.5}]},
            "vary":[{"name":"point","lower":0,"upper":1,"steps":2}]
        }"#).unwrap();
        let json = serde_json::to_value(robustness(request).unwrap()).unwrap();
        assert_eq!(json["bf10"][0], 0.0);
        assert_eq!(json["support"][0], "H0");
    }

    #[test]
    fn robustness_json_writes_null_where_there_is_no_bayes_factor() {
        // A uniform prior whose minimum reaches its maximum is no prior at all.
        let output =
            robustness_from_json(r#"[{"name":"min","lower":5,"upper":20,"steps":3}]"#).unwrap();
        let json = serde_json::to_value(&output).unwrap();
        assert_eq!(json["x"], serde_json::json!([5.0, 10.0, 15.0, 20.0]));
        assert_eq!(json["original"], 1);
        assert!(json["bf10"][2].is_number());
        assert!(json["bf10"][3].is_null());
        assert!(json["support"][3].is_null());
        assert!(
            json["regions"][json["regions"].as_array().unwrap().len() - 1]["support"].is_null()
        );
        assert!(json.get("y").is_none());
    }

    #[test]
    fn robustness_json_grid_is_in_rows_of_the_first_parameter() {
        let output = robustness_from_json(
            r#"[{"name":"min","lower":5,"upper":20,"steps":3},{"name":"max","lower":10,"upper":40,"steps":3}]"#,
        )
        .unwrap();
        let RobustnessOutput::Grid(grid) = output else {
            panic!("two parameters were varied")
        };
        assert_eq!(grid.x, [5.0, 10.0, 15.0, 20.0]);
        assert_eq!(grid.y, [10.0, 20.0, 30.0, 40.0]);
        for (j, max) in grid.y.iter().enumerate() {
            for (i, min) in grid.x.iter().enumerate() {
                assert_eq!(grid.bf10[j * 4 + i].is_none(), min >= max);
            }
        }
    }

    #[test]
    fn robustness_json_reports_requests_it_cannot_carry_out() {
        let message = |vary| robustness_from_json(vary).unwrap_err().to_string();
        assert_eq!(message("[]"), "one or two parameters can be varied, not 0");
        assert_eq!(
            message(r#"[{"name":"scale","lower":1,"upper":2}]"#),
            "a uniform prior has no scale"
        );
        assert_eq!(
            message(r#"[{"name":"n","lower":1,"upper":2}]"#),
            "N is not a parameter of a prior"
        );
        assert_eq!(
            message(r#"[{"name":"max","lower":30,"upper":40}]"#),
            "the range for max (30 to 40) must include the model's own max (20)"
        );
    }
}

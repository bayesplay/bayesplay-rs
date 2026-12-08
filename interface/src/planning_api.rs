//! JSON requests and responses for fixed-effect sample size planning.

use crate::{InterfaceError, PriorInterface};
use bayesplay::prelude::{
    Likelihood, LikelihoodError, NoncentralD2Likelihood, NoncentralDLikelihood, NormalLikelihood,
};
use planning::{PlannedStudy, SequentialStudy};
use serde::{Deserialize, Serialize};

pub use planning::{PlannedRates, Stopped};

/// Fixed-sample designs in the requested output order.
///
/// # Examples
///
/// Compare two one-sample effect-size designs using a Cauchy alternative and a point null.
///
/// ```
/// use interface::{FixedPlanningInterface, fixed_planning};
///
/// let json = r#"
/// {
///   "designs": {
///     "family": "noncentral_d",
///     "sample_sizes": [20, 40]
///   },
///   "alternative": {
///     "family": "cauchy",
///     "params": [
///       {"name": "location", "value": 0},
///       {"name": "scale", "value": 0.707}
///     ]
///   },
///   "null": {
///     "family": "point",
///     "params": [{"name": "point", "value": 0}]
///   },
///   "effect": 0.5,
///   "cutoff": 3
/// }
/// "#;
///
/// let request: FixedPlanningInterface = serde_json::from_str(json).unwrap();
/// let rates = fixed_planning(request).unwrap();
/// assert_eq!(rates.len(), 2);
/// let first = rates[0].as_ref().unwrap();
/// let second = rates[1].as_ref().unwrap();
/// assert!(second.h1 > first.h1);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedPlanningInterface {
    pub designs: FixedDesignsInterface,
    pub alternative: PriorInterface,
    pub null: PriorInterface,
    pub effect: f64,
    /// Evidence threshold, defaulting to 3.
    pub cutoff: Option<f64>,
}

/// The candidate designs to evaluate, in output order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum FixedDesignsInterface {
    Normal {
        standard_errors: Vec<f64>,
    },
    NoncentralD {
        sample_sizes: Vec<usize>,
    },
    NoncentralD2 {
        /// Each pair gives the sample sizes of the first and second group.
        sample_sizes: Vec<[usize; 2]>,
    },
}

/// Compute outcome probabilities, using null entries for unresolved designs.
pub fn fixed_planning(
    request: FixedPlanningInterface,
) -> Result<Vec<Option<PlannedRates>>, InterfaceError> {
    let likelihoods = match request.designs {
        FixedDesignsInterface::Normal { standard_errors } => standard_errors
            .into_iter()
            .map(|se| NormalLikelihood::new(0.0, se).map(Into::into))
            .collect(),
        FixedDesignsInterface::NoncentralD { sample_sizes } => one_sample_likelihoods(sample_sizes),
        FixedDesignsInterface::NoncentralD2 { sample_sizes } => {
            two_sample_likelihoods(sample_sizes)
        }
    }?;
    let study = PlannedStudy {
        likelihoods,
        alt: request.alternative.try_into()?,
        nul: request.null.try_into()?,
        effect: request.effect,
        cutoff: request.cutoff.unwrap_or(3.0),
    };
    Ok(planning::planned_rates(&study)?)
}

fn one_sample_likelihoods(sample_sizes: Vec<usize>) -> Result<Vec<Likelihood>, LikelihoodError> {
    sample_sizes
        .into_iter()
        .map(|n| NoncentralDLikelihood::new(0.0, n as f64).map(Into::into))
        .collect()
}

fn two_sample_likelihoods(
    sample_sizes: Vec<[usize; 2]>,
) -> Result<Vec<Likelihood>, LikelihoodError> {
    sample_sizes
        .into_iter()
        .map(|[n1, n2]| NoncentralD2Likelihood::new(0.0, n1 as f64, n2 as f64).map(Into::into))
        .collect()
}

/// Cumulative sample sizes at successive analyses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
pub enum SequentialLooksInterface {
    Normal {
        sample_sizes: Vec<usize>,
        population_sd: f64,
    },
    NoncentralD {
        sample_sizes: Vec<usize>,
    },
    NoncentralD2 {
        /// Each pair gives cumulative sample sizes for the first and second group.
        sample_sizes: Vec<[usize; 2]>,
    },
}

/// One sequential batch at a fixed generating effect. Omitted simulation
/// options inherit the planning crate's defaults.
///
/// # Examples
///
/// Simulate two looks at a one-sample effect size using a Cauchy alternative and a point null.
///
/// ```
/// use interface::{SequentialPlanningInterface, sequential_planning};
///
/// let json = r#"
/// {
///   "looks": {
///     "family": "noncentral_d",
///     "sample_sizes": [20, 40]
///   },
///   "alternative": {
///     "family": "cauchy",
///     "params": [
///       {"name": "location", "value": 0},
///       {"name": "scale", "value": 0.707}
///     ]
///   },
///   "null": {
///     "family": "point",
///     "params": [{"name": "point", "value": 0}]
///   },
///   "effect": 0.5,
///   "cutoff": 3,
///   "studies": 32,
///   "seed": "18446744073709551615",
///   "keep_paths": 4
/// }
/// "#;
///
/// let request: SequentialPlanningInterface = serde_json::from_str(json).unwrap();
/// let result = sequential_planning(request).unwrap().unwrap();
/// assert_eq!(result.ended_at.len(), 2);
/// assert_eq!(result.paths.len(), 4);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequentialPlanningInterface {
    pub looks: SequentialLooksInterface,
    pub alternative: PriorInterface,
    pub null: PriorInterface,
    pub effect: f64,
    pub cutoff: Option<f64>,
    pub studies: Option<usize>,
    /// Seeds above JavaScript's safe integer range should arrive as decimal strings.
    pub seed: Option<PlanningSeed>,
    pub keep_paths: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PlanningSeed {
    Number(u64),
    Decimal(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequentialPlanningOutput {
    pub stopped: Vec<Stopped>,
    pub ended_at: Vec<f64>,
    pub ended_by: Vec<f64>,
    pub average_size: f64,
    pub rates: PlannedRates,
    /// Ordinary-scale BF10. A null entry represents positive infinity.
    pub paths: Vec<Vec<Option<f64>>>,
}

/// Simulate the batch, returning null if the numerical result is unresolved.
pub fn sequential_planning(
    request: SequentialPlanningInterface,
) -> Result<Option<SequentialPlanningOutput>, InterfaceError> {
    let alt = request.alternative.try_into()?;
    let nul = request.null.try_into()?;
    let cutoff = request.cutoff.unwrap_or(3.0);
    let mut study = match request.looks {
        SequentialLooksInterface::Normal {
            sample_sizes,
            population_sd,
        } => SequentialStudy::normal(
            sample_sizes,
            population_sd,
            alt,
            nul,
            request.effect,
            cutoff,
        ),
        SequentialLooksInterface::NoncentralD { sample_sizes } => SequentialStudy::new(
            one_sample_likelihoods(sample_sizes)?,
            alt,
            nul,
            request.effect,
            cutoff,
        ),
        SequentialLooksInterface::NoncentralD2 { sample_sizes } => SequentialStudy::new(
            two_sample_likelihoods(sample_sizes)?,
            alt,
            nul,
            request.effect,
            cutoff,
        ),
    };
    study.studies = request.studies.unwrap_or(study.studies);
    study.seed = match request.seed {
        Some(PlanningSeed::Number(seed)) => seed,
        Some(PlanningSeed::Decimal(seed)) => seed.parse()?,
        None => study.seed,
    };
    study.keep_paths = request.keep_paths.unwrap_or(study.keep_paths);
    Ok(
        planning::sequential_rates(&study)?.map(|result| SequentialPlanningOutput {
            stopped: result.stopped,
            ended_at: result.ended_at,
            ended_by: result.ended_by,
            average_size: result.average_size,
            rates: result.rates,
            paths: result
                .paths
                .into_iter()
                .map(|path| {
                    path.into_iter()
                        .map(|bf| bf.is_finite().then_some(bf))
                        .collect()
                })
                .collect(),
        }),
    )
}

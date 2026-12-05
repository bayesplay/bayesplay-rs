//! Fixed-sample evidence probabilities at a specified generating effect.

use bayesplay::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{Conclusions, PlannedStudy, PlanningError, Support, conclusions};

/// Probabilities of the three possible decisions for one fixed-sample design.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannedRates {
    #[serde(rename = "H0")]
    pub h0: f64,
    pub inconclusive: f64,
    #[serde(rename = "H1")]
    pub h1: f64,
}

/// Compute evidence rates in the input order at the study's fixed effect.
///
/// Uses the decision intervals from [`conclusions`], including their extension
/// into the outer tails. Individual boundary points have zero mass for the
/// supported continuous likelihoods. An unresolved design or interval mass
/// gives `None` at that index. Invalid study inputs fail the batch.
pub fn planned_rates(study: &PlannedStudy) -> Result<Vec<Option<PlannedRates>>, PlanningError> {
    let regions = conclusions(study)?;
    let effect = Prior::from(
        PointPrior::new(study.effect).map_err(|_| PlanningError::InvalidEffect(study.effect))?,
    );
    Ok(study
        .likelihoods
        .iter()
        .zip(regions)
        .map(|(&design, regions)| interval_rates(&regions?, &(design * effect).predictive()))
        .collect())
}

fn interval_rates(regions: &Conclusions, truth: &Predictive) -> Option<PlannedRates> {
    let mut rates = PlannedRates {
        h0: 0.0,
        inconclusive: 0.0,
        h1: 0.0,
    };
    let mut lower = None;
    for (i, decision) in regions.supports().iter().enumerate() {
        let upper = regions.boundaries().get(i).copied();
        let mass = truth.probability_between(lower, upper).ok()?;
        if !(0.0..=1.0).contains(&mass) {
            return None;
        }
        match decision {
            Support::H0 => rates.h0 += mass,
            Support::Inconclusive => rates.inconclusive += mass,
            Support::H1 => rates.h1 += mass,
        }
        lower = upper;
    }
    ((rates.h0 + rates.inconclusive + rates.h1 - 1.0).abs() <= 1e-9).then_some(rates)
}

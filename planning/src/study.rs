use bayesplay::prelude::*;

use crate::evidence::validate_cutoff;
use crate::{Conclusions, PlanningError};

/// Candidate likelihood designs and the hypotheses used to analyse each one.
#[derive(Clone, Debug)]
pub struct PlannedStudy {
    /// The stored observation is ignored for each design.
    pub likelihoods: Vec<Likelihood>,
    /// Analysis prior under H1.
    pub alt: Prior,
    /// Analysis prior under H0.
    pub nul: Prior,
    /// Fixed generating effect for planning outcome probabilities.
    pub effect: f64,
    /// BF10 threshold for H1; its reciprocal is the H0 threshold.
    pub cutoff: f64,
}

/// Find the critical observations for each design in input order.
/// Normal means and one- and two-group d use a finite search window; a
/// sufficiently narrow region or a crossing outside that window may be missed.
/// The fixed-effect generating distribution has at most 0.00005 probability
/// in each omitted tail, as evaluated by the predictive engine.
/// An unresolved calculation gives `None` for that design. Invalid inputs
/// and unsupported likelihood families return an error with the latter indexed.
pub fn conclusions(study: &PlannedStudy) -> Result<Vec<Option<Conclusions>>, PlanningError> {
    validate_cutoff(study.cutoff)?;
    if study.likelihoods.is_empty() {
        return Err(PlanningError::NoDesigns);
    }
    if !study.effect.is_finite() {
        return Err(PlanningError::InvalidEffect(study.effect));
    }
    for (which, prior) in [("alternative", study.alt), ("null", study.nul)] {
        prior.validate().map_err(|e| PlanningError::InvalidPrior {
            which,
            reason: e.to_string(),
        })?;
    }
    let generating = Prior::from(
        PointPrior::new(study.effect).map_err(|_| PlanningError::InvalidEffect(study.effect))?,
    );
    let cutoff = study.cutoff.ln();
    let (lo, hi) = design_range(study.alt, study.nul);
    study
        .likelihoods
        .iter()
        .copied()
        .enumerate()
        .map(|(index, design)| {
            if !matches!(
                design,
                Likelihood::Normal(_) | Likelihood::NoncentralD(_) | Likelihood::NoncentralD2(_)
            ) {
                return Err(PlanningError::InvalidDesign {
                    index,
                    reason: format!("unsupported planning likelihood {:?}", design.family()),
                });
            }
            let invalid = |e: IntegralError| PlanningError::InvalidDesign {
                index,
                reason: e.to_string(),
            };
            let alt = (design * study.alt).predictive();
            let nul = (design * study.nul).predictive();
            let truth = (design * generating).predictive();
            // The core whole-support query validates each design/prior pairing.
            for predictive in [alt, nul, truth] {
                predictive
                    .probability_between(None, None)
                    .map_err(invalid)?;
            }
            let (_, width) = design.peak_hint();
            let Some(edges) = search_segments(&truth, lo - width, hi + width) else {
                return Ok(None);
            };
            Ok(Conclusions::find(
                |x| alt.log_predictive_ratio(&nul, x).ok(),
                &edges,
                cutoff,
            ))
        })
        .collect()
}

// Cover the centres and characteristic spreads of both analysis models.
// The generating effect cannot change the evidence boundaries.
fn design_range(alt: Prior, nul: Prior) -> (f64, f64) {
    let extent = |p: Prior| {
        let (lo, hi) = p.range_or_default();
        // Bounded beta priors use their full support. For symmetric beta-prime,
        // planning uses the median (1) and a unit spread on the effect scale.
        let (centre, spread) = match p {
            Prior::Beta(_) => return (lo, hi),
            Prior::BetaPrime(_) => (1.0, 1.0),
            _ => match p.peak_hint() {
                Some(hint) => hint,
                None => return (lo, hi),
            },
        };
        (
            (centre - 4.0 * spread).clamp(lo, hi),
            (centre + 4.0 * spread).clamp(lo, hi),
        )
    };
    let (a, b) = extent(alt);
    let (c, d) = extent(nul);
    (a.min(c), b.max(d))
}

// Each omitted tail gets half of the 0.0001 total probability budget.
const TAIL_BUDGET: f64 = 0.00005;

fn search_segments(truth: &Predictive, lo: f64, hi: f64) -> Option<Vec<f64>> {
    if !(lo < hi && (hi - lo).is_finite()) {
        return None;
    }
    let centre = lo.midpoint(hi);
    let mut edges = Vec::new();
    for (start, lower_tail) in [(lo, true), (hi, false)] {
        let mut edge = start;
        loop {
            edges.push(edge);
            let tail = if lower_tail {
                truth.probability_between(None, Some(edge))
            } else {
                truth.probability_between(Some(edge), None)
            }
            .ok()?;
            if !(0.0..=1.0).contains(&tail) {
                return None;
            }
            if tail <= TAIL_BUDGET {
                break;
            }
            let next = edge + (edge - centre);
            if !next.is_finite() || next == edge {
                return None;
            }
            edge = next;
        }
        if lower_tail {
            edges.reverse();
        }
    }
    Some(edges)
}

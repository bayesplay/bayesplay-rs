//! Fixed-effect sequential studies with direct Bayes-factor stopping decisions.

use bayesplay::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::evidence::validate_cutoff;
use crate::{PlannedRates, PlanningError, Rng, RunningStats, Support, one_sample_d, two_sample_d};

/// Input schedule for a sequential study.
#[derive(Clone, Debug)]
pub enum SequentialLooks {
    /// Cumulative participant counts and known population standard deviation.
    Normal {
        sample_sizes: Vec<usize>,
        population_sd: f64,
    },
    /// One- or two-group d likelihoods, which carry their group sizes.
    EffectSize(Vec<Likelihood>),
}

/// One batch of studies with a common fixed generating effect and ordered looks.
#[derive(Clone, Debug)]
pub struct SequentialStudy {
    pub looks: SequentialLooks,
    pub alt: Prior,
    pub nul: Prior,
    pub effect: f64,
    pub cutoff: f64,
    pub studies: usize,
    pub seed: u64,
    pub keep_paths: usize,
}

impl SequentialStudy {
    /// Construct a schedule of one- or two-group d likelihoods.
    /// Defaults to 5,000 studies, seed 1234 and the first 30 BF10 paths.
    pub fn new(looks: Vec<Likelihood>, alt: Prior, nul: Prior, effect: f64, cutoff: f64) -> Self {
        Self::with_looks(SequentialLooks::EffectSize(looks), alt, nul, effect, cutoff)
    }

    /// Plan normal means using cumulative participant counts and a known population SD.
    pub fn normal(
        sample_sizes: Vec<usize>,
        population_sd: f64,
        alt: Prior,
        nul: Prior,
        effect: f64,
        cutoff: f64,
    ) -> Self {
        Self::with_looks(
            SequentialLooks::Normal {
                sample_sizes,
                population_sd,
            },
            alt,
            nul,
            effect,
            cutoff,
        )
    }

    fn with_looks(
        looks: SequentialLooks,
        alt: Prior,
        nul: Prior,
        effect: f64,
        cutoff: f64,
    ) -> Self {
        Self {
            looks,
            alt,
            nul,
            effect,
            cutoff,
            studies: 5_000,
            seed: 1234,
            keep_paths: 30,
        }
    }
}

/// Fractions of the original batch that have reached each evidence threshold.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stopped {
    #[serde(rename = "H0")]
    pub h0: f64,
    #[serde(rename = "H1")]
    pub h1: f64,
}

/// Stopping summaries in scheduled look order, for one fixed generating effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stopping {
    /// Cumulative decisive shares through each look.
    pub stopped: Vec<Stopped>,
    /// Fraction ending at each look, including undecided studies at the last look.
    pub ended_at: Vec<f64>,
    /// Cumulative fraction ended through each look.
    pub ended_by: Vec<f64>,
    /// Mean number of participants at stopping, summed across arms for two-group designs.
    pub average_size: f64,
    pub rates: PlannedRates,
    /// BF10 at each visited look for the first requested studies, in study order.
    pub paths: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
enum Design {
    Normal { n: usize, sd: f64 },
    One(usize),
    Two(usize, usize),
}

fn participant_count(n: f64) -> Result<usize, String> {
    if n >= 1.0 && n < usize::MAX as f64 && n.fract() == 0.0 {
        Ok(n as usize)
    } else {
        Err(format!("expected a whole participant count, got {n}"))
    }
}

impl Design {
    fn from_likelihood(likelihood: Likelihood) -> Result<Self, String> {
        likelihood.validate().map_err(|e| e.to_string())?;
        match likelihood {
            Likelihood::Normal(_) => {
                Err("use SequentialStudy::normal with participant counts and population SD".into())
            }
            Likelihood::NoncentralD(group) if group.n >= 2.0 => {
                Ok(Self::One(participant_count(group.n)?))
            }
            Likelihood::NoncentralD2(groups) if groups.n1 + groups.n2 > 2.0 => Ok(Self::Two(
                participant_count(groups.n1)?,
                participant_count(groups.n2)?,
            )),
            _ => Err("expected one- or two-group d with positive degrees of freedom".into()),
        }
    }

    fn size(self) -> f64 {
        match self {
            Self::Normal { n, .. } | Self::One(n) => n as f64,
            Self::Two(a, b) => a as f64 + b as f64,
        }
    }

    fn follows(self, previous: Self) -> bool {
        match (self, previous) {
            (Self::Normal { n, .. }, Self::Normal { n: previous, .. }) => n > previous,
            (Self::One(n), Self::One(m)) => n > m,
            (Self::Two(a, b), Self::Two(c, d)) => a >= c && b >= d && (a > c || b > d),
            _ => false,
        }
    }
}

impl SequentialLooks {
    fn design_at(&self, index: usize) -> Result<(Design, Likelihood), String> {
        match self {
            Self::Normal {
                sample_sizes,
                population_sd,
            } => {
                let n = sample_sizes[index];
                if n == 0 {
                    return Err("sample size must be positive".into());
                }
                if !population_sd.is_finite() || *population_sd <= 0.0 {
                    return Err("population SD must be positive and finite".into());
                }
                let se = population_sd / (n as f64).sqrt();
                let likelihood = NormalLikelihood::new(0.0, se).map_err(|e| e.to_string())?;
                Ok((
                    Design::Normal {
                        n,
                        sd: *population_sd,
                    },
                    likelihood.into(),
                ))
            }
            Self::EffectSize(looks) => {
                let likelihood = looks[index];
                Ok((Design::from_likelihood(likelihood)?, likelihood))
            }
        }
    }
}

struct Look {
    design: Design,
    alt: Predictive,
    nul: Predictive,
}

fn prepare(study: &SequentialStudy) -> Result<Vec<Look>, PlanningError> {
    validate_cutoff(study.cutoff)?;
    if study.studies == 0 {
        return Err(PlanningError::NoStudies);
    }
    let look_count = match &study.looks {
        SequentialLooks::Normal { sample_sizes, .. } => sample_sizes.len(),
        SequentialLooks::EffectSize(looks) => looks.len(),
    };
    if look_count == 0 {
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
    let mut looks: Vec<Look> = Vec::with_capacity(look_count);
    for index in 0..look_count {
        let invalid = |reason: String| PlanningError::InvalidDesign { index, reason };
        let (design, likelihood) = study.looks.design_at(index).map_err(invalid)?;
        if looks
            .last()
            .is_some_and(|last| !design.follows(last.design))
        {
            return Err(invalid(
                "looks must use one family with increasing sample sizes without shrinking either group".into(),
            ));
        }
        let alt = (likelihood * study.alt).predictive();
        let nul = (likelihood * study.nul).predictive();
        for model in [&alt, &nul] {
            model
                .probability_between(None, None)
                .map_err(|e| invalid(e.to_string()))?;
        }
        looks.push(Look { design, alt, nul });
    }
    Ok(looks)
}

struct End {
    look: usize,
    support: Support,
    path: Option<Vec<f64>>,
}

fn sample_group_to_size(
    group: &mut RunningStats,
    target_count: usize,
    mean: f64,
    sd: f64,
    rng: &mut Rng,
) {
    while group.count() < target_count {
        group.push(mean + sd * rng.normal());
    }
}

#[derive(Default)]
struct StudyData {
    first_group: RunningStats,
    second_group: RunningStats,
}

impl StudyData {
    fn observation_at(&mut self, design: Design, effect: f64, rng: &mut Rng) -> f64 {
        match design {
            Design::Normal { n, sd } => {
                sample_group_to_size(&mut self.first_group, n, effect, sd, rng);
                self.first_group.mean()
            }
            Design::One(n) => {
                sample_group_to_size(&mut self.first_group, n, effect, 1.0, rng);
                one_sample_d(&self.first_group)
            }
            Design::Two(n1, n2) => {
                sample_group_to_size(&mut self.first_group, n1, effect, 1.0, rng);
                sample_group_to_size(&mut self.second_group, n2, 0.0, 1.0, rng);
                two_sample_d(&self.first_group, &self.second_group)
            }
        }
    }
}

fn simulate(study: &SequentialStudy, looks: &[Look], log_cutoff: f64, index: usize) -> Option<End> {
    let mut rng = Rng::new(study.seed.wrapping_add(index as u64));
    let mut data = StudyData::default();
    let mut path = (index < study.keep_paths).then(Vec::new);
    for (i, look) in looks.iter().enumerate() {
        let observation = data.observation_at(look.design, study.effect, &mut rng);
        if !observation.is_finite() {
            return None;
        }
        let score = look.alt.log_predictive_ratio(&look.nul, observation).ok()?;
        if score.is_nan() {
            return None;
        }
        let support = Support::of_log(score, log_cutoff);
        if let Some(path) = &mut path {
            path.push(score.exp());
        }
        if support != Support::Inconclusive || i + 1 == looks.len() {
            return Some(End {
                look: i,
                support,
                path,
            });
        }
    }
    unreachable!("validated nonempty schedule")
}

/// Simulate one batch and stop each study at its first decisive look.
/// Invalid inputs return an error. An undefined statistic or Bayes factor in
/// any study returns `Ok(None)` for the batch. Paths store BF10 on the ordinary scale.
///
/// ```
/// use bayesplay::prelude::*;
/// use planning::{SequentialStudy, sequential_rates};
///
/// let point = |x| PointPrior::new(x).unwrap().into();
/// let study = SequentialStudy::normal(vec![25, 50, 100], 2.0, point(0.5), point(0.0), 0.25, 3.0);
/// let result = sequential_rates(&study).unwrap().unwrap();
/// assert_eq!(result.ended_by.last(), Some(&1.0));
/// assert_eq!(result.paths.len(), 30);
/// ```
pub fn sequential_rates(study: &SequentialStudy) -> Result<Option<Stopping>, PlanningError> {
    let looks = prepare(study)?;
    let log_cutoff = study.cutoff.ln();
    let simulate_index = |i| simulate(study, &looks, log_cutoff, i);
    #[cfg(not(target_arch = "wasm32"))]
    let ends: Vec<_> = (0..study.studies)
        .into_par_iter()
        .map(simulate_index)
        .collect();
    #[cfg(target_arch = "wasm32")]
    let ends: Vec<_> = (0..study.studies).map(simulate_index).collect();
    let mut counts = vec![[0usize; 3]; looks.len()];
    let mut paths = Vec::with_capacity(study.keep_paths.min(study.studies));
    for end in ends {
        let Some(end) = end else { return Ok(None) };
        let decision = match end.support {
            Support::H0 => 0,
            Support::Inconclusive => 1,
            Support::H1 => 2,
        };
        counts[end.look][decision] += 1;
        if let Some(path) = end.path {
            paths.push(path);
        }
    }
    let share = |n: usize| n as f64 / study.studies as f64;
    let mut stopped = Vec::new();
    let mut ended_at = Vec::new();
    let mut ended_by = Vec::new();
    let (mut h0, mut h1, mut ended) = (0, 0, 0);
    let mut average_size = 0.0;
    for (look, [null, undecided, alt]) in looks.iter().zip(counts) {
        h0 += null;
        h1 += alt;
        let at = null + undecided + alt;
        ended += at;
        stopped.push(Stopped {
            h0: share(h0),
            h1: share(h1),
        });
        ended_at.push(share(at));
        ended_by.push(share(ended));
        average_size += share(at) * look.design.size();
    }
    let rates = PlannedRates {
        h0: share(h0),
        inconclusive: share(ended - h0 - h1),
        h1: share(h1),
    };
    Ok(Some(Stopping {
        stopped,
        ended_at,
        ended_by,
        average_size,
        rates,
        paths,
    }))
}

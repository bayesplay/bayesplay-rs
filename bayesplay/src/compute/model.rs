//! Bayesian model computation.
//! This module provides types for combining priors and likelihoods into models,
//! and computing posteriors, marginal likelihoods, and predictive distributions.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Mul;

use rmath::integration::ln_integrate_kernel;
use serde::{Deserialize, Serialize};

use crate::common::Auc;
use crate::common::Function;
use crate::common::LogFunction;
use crate::common::Range;
use crate::common::Validate;
use crate::common::{IntegralError, Integrate, requested_bounds};

use crate::likelihood::*;
use crate::prior::*;

/// Computes Bayes factors for several alternative priors against one null.
/// The null marginal is integrated once. Noncentral likelihood evaluations
/// at identical nodes are reused across alternatives within the batch.
pub fn bayesfactors(
    likelihood: Likelihood,
    alternatives: &[Option<Prior>],
    null: Prior,
) -> Result<Vec<Option<f64>>, IntegralError> {
    let batch = BayesFactorBatch::new(likelihood, null)?;
    Ok(batch
        .marginals(alternatives)
        .map(|alternative| Some((alternative?.log_value - batch.null.log_value).exp()))
        .collect())
}

/// A likelihood and the null marginal shared by a batch of comparisons.
pub struct BayesFactorBatch {
    likelihood: Likelihood,
    null: Auc,
}

impl BayesFactorBatch {
    pub fn new(likelihood: Likelihood, null: Prior) -> Result<Self, IntegralError> {
        Ok(Self {
            likelihood,
            null: (likelihood * null).integral()?,
        })
    }

    pub fn null_marginal(&self) -> Auc {
        self.null
    }

    /// Evaluates alternatives in order, with a gap for each missing or invalid
    /// prior. Each run reuses noncentral likelihood evaluations at repeated nodes.
    pub fn marginals<'a>(
        &self,
        alternatives: &'a [Option<Prior>],
    ) -> impl Iterator<Item = Option<Auc>> + 'a {
        let likelihood = self.likelihood;
        let cache_likelihood = alternatives.len() > 1
            && matches!(
                likelihood,
                Likelihood::NoncentralD(_)
                    | Likelihood::NoncentralD2(_)
                    | Likelihood::NoncentralT(_)
            );
        let cache = RefCell::new(HashMap::new());
        let evaluate = move |x: f64| {
            let mut cache = cache.borrow_mut();
            let key = x.to_bits();
            if let Some(&value) = cache.get(&key) {
                return Ok(value);
            }
            let value = likelihood.ln_function(x)?;
            if cache.len() < 65_536 {
                cache.insert(key, value);
            }
            Ok(value)
        };

        alternatives.iter().map(move |&prior| {
            let model = likelihood * prior?;
            if cache_likelihood {
                model.integral_with(&evaluate).ok()
            } else {
                model.integral().ok()
            }
        })
    }
}

/// A Bayesian model combining a prior distribution with a likelihood function.
///
/// A model is the fundamental building block for Bayesian inference. It combines:
/// - A **prior** representing beliefs about parameter values before seeing data
/// - A **likelihood** representing the probability of the observed data given parameters
///
/// # Creating Models
///
/// Models are created by multiplying a prior and a likelihood (order doesn't matter):
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
/// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
///
/// // Both of these create the same model
/// let model1: Model = likelihood * prior;
/// let model2: Model = prior * likelihood;
/// ```
///
/// # Computing Posteriors
///
/// Use [`Model::posterior()`] to compute the posterior distribution:
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
/// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
/// let model: Model = likelihood * prior;
///
/// let posterior = model.posterior().unwrap();
///
/// // Evaluate the posterior at a point
/// let density = posterior.function(0.4).unwrap();
/// ```
///
/// # Computing Bayes Factors
///
/// The marginal likelihood (integral of the model) can be used to compute
/// Bayes factors for hypothesis testing:
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
///
/// // H1: effect follows a normal distribution
/// let h1_prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
/// let h1_model: Model = likelihood * h1_prior;
///
/// // H0: effect is exactly zero
/// let h0_prior: Prior = PointPrior::new(0.0).unwrap().into();
/// let h0_model: Model = likelihood * h0_prior;
///
/// // Bayes factor (BF10)
/// let bf10 = h1_model.integral().unwrap() / h0_model.integral().unwrap();
/// ```
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq)]
pub struct Model {
    /// The prior distribution over parameter values.
    pub prior: Prior,
    /// The likelihood function for the observed data.
    pub likelihood: Likelihood,
}

impl Model {
    /// Returns the observed data value from the likelihood.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use bayesplay::prelude::*;
    ///
    /// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
    /// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
    /// let model: Model = likelihood * prior;
    ///
    /// assert_eq!(model.get_observation(), Some(0.5));
    /// ```
    pub fn get_observation(&self) -> Option<f64> {
        self.likelihood.get_observation()
    }

    /// Computes the posterior distribution.
    ///
    /// The posterior is computed by normalizing the product of the prior and
    /// likelihood by the marginal likelihood (the integral of the model).
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be integrated (e.g., invalid
    /// parameters or numerical integration failure), or if it has no mass.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use bayesplay::prelude::*;
    ///
    /// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
    /// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
    /// let model: Model = likelihood * prior;
    ///
    /// let posterior = model.posterior().unwrap();
    ///
    /// // The posterior integrates to 1
    /// let area = posterior.integral().unwrap();
    /// assert!((area - 1.0).abs() < 0.001);
    /// ```
    pub fn posterior(&self) -> Result<Posterior, IntegralError> {
        let ln_constant = self.ln_integrate(None, None)?;
        if !ln_constant.is_finite() {
            return Err(IntegralError::DegeneratePosterior(ln_constant.exp()));
        }
        Ok(Posterior {
            model: *self,
            ln_constant,
        })
    }

    /// The natural logarithm of [`Integrate::integrate`]: the log of the
    /// integral of prior × likelihood over `[lb, ub]` (intersected with the
    /// prior's support), computed without underflow.
    ///
    /// ```rust
    /// use bayesplay::prelude::*;
    ///
    /// // The marginal is ~1e-174, far below what `integrate` can represent
    /// // relative to its tails, but its logarithm is exact.
    /// let likelihood: Likelihood = NormalLikelihood::new(40.0, 1.0).unwrap().into();
    /// let model = likelihood * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap());
    /// let expected = -400.0 - 0.5 * (4.0 * std::f64::consts::PI).ln();
    /// assert!((model.ln_integrate(None, None).unwrap() - expected).abs() < 1e-8);
    /// ```
    pub fn ln_integrate(&self, lb: Option<f64>, ub: Option<f64>) -> Result<f64, IntegralError> {
        self.ln_integrate_with(lb, ub, |x| self.likelihood.ln_function(x))
    }

    /// Computes the marginal using a caller-supplied log-likelihood evaluator.
    ///
    /// The evaluator must return the natural log of the model's likelihood at
    /// the supplied parameter, with negative infinity representing zero density.
    /// It may be called repeatedly at the same parameter. The model still
    /// validates both distributions and determines the integration bounds.
    fn integral_with(
        &self,
        evaluate: impl Fn(f64) -> Result<f64, LikelihoodError>,
    ) -> Result<Auc, IntegralError> {
        Ok(Auc::from_ln(self.ln_integrate_with(None, None, evaluate)?))
    }

    fn ln_integrate_with(
        &self,
        lb: Option<f64>,
        ub: Option<f64>,
        evaluate: impl Fn(f64) -> Result<f64, LikelihoodError>,
    ) -> Result<f64, IntegralError> {
        self.prior.validate()?;
        self.likelihood.validate()?;
        let (lb, ub) = requested_bounds(lb, ub, self.range_or_default())?;
        if let Prior::Point(point) = self.prior {
            return if (lb..=ub).contains(&point.point) {
                Ok(evaluate(point.point)?)
            } else {
                Ok(f64::NEG_INFINITY)
            };
        }
        let likelihood_peak = self.likelihood.peak_hint();
        let prior_peak = self.prior.peak_hint();
        // A prior at least as wide as the likelihood is smooth across the
        // likelihood's window, so it only needs a window of its own when it is
        // the narrower of the two. Its centre still guides the mode search.
        let windows = [
            Some(likelihood_peak),
            prior_peak.filter(|&(_, width)| width < likelihood_peak.1),
        ];
        let landmarks = prior_peak.map(|(centre, _)| centre);
        let ln_prior = self.prior.ln_kernel()?;
        ln_integrate_kernel(
            |x| -> Result<f64, IntegralError> { Ok(ln_prior(x)? + evaluate(x)?) },
            lb,
            ub,
            windows.into_iter().flatten(),
            landmarks,
        )
        .map_err(IntegralError::from)
    }

    /// Creates a predictive distribution from the model.
    ///
    /// The predictive distribution gives the probability of future observations
    /// by integrating over the prior distribution of parameters.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use bayesplay::prelude::*;
    ///
    /// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
    /// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
    /// let model: Model = likelihood * prior;
    ///
    /// let predictive = model.predictive();
    ///
    /// // Evaluate the predictive probability of a future observation
    /// let prob = predictive.function(0.3).unwrap();
    /// ```
    pub fn predictive(&self) -> Predictive {
        Predictive(*self)
    }
}

impl Range for Model {
    fn range(&self) -> (Option<f64>, Option<f64>) {
        self.prior.range()
    }
    fn default_range(&self) -> (f64, f64) {
        self.prior.default_range()
    }
}

impl LogFunction<IntegralError> for Model {
    fn ln_function(&self, x: f64) -> Result<f64, IntegralError> {
        Ok(self.prior.ln_function(x)? + self.likelihood.ln_function(x)?)
    }
}

impl Integrate<IntegralError, IntegralError> for Model {
    /// Computes the marginal likelihood: the integral of prior × likelihood
    /// over the prior's support.
    ///
    /// ```
    /// use bayesplay::prelude::*;
    ///
    /// let likelihood: Likelihood = NormalLikelihood::new(0.2, 4.0).unwrap().into();
    /// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
    /// let auc = (likelihood * prior).integral().unwrap();
    ///
    /// assert_eq!(auc.value as f32, 0.09664394965841581 as f32);
    /// ```
    fn integral(&self) -> Result<Auc, IntegralError> {
        Ok(Auc::from_ln(self.ln_integrate(None, None)?))
    }

    /// Integrates prior × likelihood over `[lb, ub]` intersected with the
    /// prior's support. Missing bounds default to the support. See
    /// [`Model::ln_integrate`] for the logarithm, which cannot underflow.
    fn integrate(&self, lb: Option<f64>, ub: Option<f64>) -> Result<f64, IntegralError> {
        Ok(self.ln_integrate(lb, ub)?.exp())
    }
}

/// A posterior distribution computed from a Bayesian model.
///
/// The posterior represents the updated beliefs about parameter values after
/// observing data. It is proportional to the product of the prior and likelihood,
/// normalized to integrate to 1.
///
/// # Evaluating the Posterior
///
/// Use the [`Function`] trait to evaluate the posterior density at parameter values:
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
/// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
/// let model: Model = likelihood * prior;
/// let posterior = model.posterior().unwrap();
///
/// // Evaluate at a single point
/// let density = posterior.function(0.4).unwrap();
///
/// // Evaluate at multiple points
/// let points = vec![0.0, 0.25, 0.5, 0.75, 1.0];
/// let densities = posterior.function(points.as_slice()).unwrap();
/// ```
///
/// # Integration
///
/// The posterior supports integration to compute probability intervals:
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
/// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
/// let model: Model = likelihood * prior;
/// let posterior = model.posterior().unwrap();
///
/// // Probability that parameter is between 0 and 1
/// let prob = posterior.integrate(Some(0.0), Some(1.0)).unwrap();
/// ```
#[derive(Debug, Copy, Clone)]
pub struct Posterior {
    model: Model,
    /// Log of the model's integral (the marginal likelihood).
    ln_constant: f64,
}

/// A predictive distribution from a Bayesian model.
///
/// The predictive distribution gives the probability of future observations
/// by averaging the likelihood over all possible parameter values, weighted
/// by the prior.
///
/// # Examples
///
/// ```rust
/// use bayesplay::prelude::*;
///
/// let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
/// let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
/// let model: Model = likelihood * prior;
///
/// let predictive = model.predictive();
///
/// // What's the probability of observing a value of 0.3?
/// let prob = predictive.function(0.3).unwrap();
/// ```
#[derive(Debug, Copy, Clone)]
pub struct Predictive(Model);

impl LogFunction<IntegralError> for Posterior {
    fn ln_function(&self, x: f64) -> Result<f64, IntegralError> {
        Ok(self.model.ln_function(x)? - self.ln_constant)
    }
}

impl Function<&[f64], Vec<Option<f64>>, IntegralError> for Posterior {
    fn function(&self, x: &[f64]) -> Result<Vec<Option<f64>>, IntegralError> {
        Ok(x.iter().map(|&x| self.function(x).ok()).collect())
    }
}

impl LogFunction<IntegralError> for Predictive {
    fn ln_function(&self, x: f64) -> Result<f64, IntegralError> {
        let mut likelihood = self.0.likelihood;
        likelihood.update_observation(x);
        // Effect-size likelihoods are t densities in t = d * sqrt(n); the
        // Jacobian makes the predictive a density over d.
        let jacobian = match likelihood {
            Likelihood::NoncentralD(l) => l.effective_n().sqrt(),
            Likelihood::NoncentralD2(l) => l.effective_n().sqrt(),
            _ => 1.0,
        };
        Ok((self.0.prior * likelihood).ln_integrate(None, None)? + jacobian.ln())
    }
}

impl Function<&[f64], Vec<Option<f64>>, IntegralError> for Predictive {
    fn function(&self, x: &[f64]) -> Result<Vec<Option<f64>>, IntegralError> {
        Ok(x.iter().map(|&x| self.function(x).ok()).collect())
    }
}

impl Predictive {
    /// Natural log of the ratio of two predictive densities (or count masses)
    /// at the same observation, with `self` in the numerator. A single zero
    /// gives signed infinity. Two zeros give an undefined-ratio error.
    ///
    /// ```
    /// use bayesplay::prelude::*;
    ///
    /// let design: Likelihood = NormalLikelihood::new(0.0, 1.0)?.into();
    /// let h1 = (design * Prior::from(PointPrior::new(1.0)?)).predictive();
    /// let h0 = (design * Prior::from(PointPrior::new(0.0)?)).predictive();
    /// assert_eq!(h1.log_predictive_ratio(&h0, 50.0)?, 49.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn log_predictive_ratio(&self, denominator: &Self, x: f64) -> Result<f64, IntegralError> {
        if !x.is_finite() {
            return Err(IntegralError::UndefinedPredictiveRatio(x));
        }
        let ratio = self.ln_function(x)? - denominator.ln_function(x)?;
        if ratio.is_nan() {
            return Err(IntegralError::UndefinedPredictiveRatio(x));
        }
        Ok(ratio)
    }

    /// Probability that a future observation lies between the inclusive bounds.
    /// Use `None` for an open-ended tail. Bounds are on the observation scale
    /// (for example, observed Cohen's d or a number of successes).
    ///
    /// Supports normal, one- and two-group d, and binomial likelihoods.
    /// A point prior holds the true effect fixed. A continuous prior averages
    /// the conditional probability over its configured range.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid models, unsupported likelihoods, nonfinite
    /// or reversed supplied bounds, or a numerical integration failure.
    ///
    /// ```
    /// use bayesplay::prelude::*;
    ///
    /// let coin: Likelihood = BinomialLikelihood::new(0.0, 30.0)?.into();
    /// let effect: Prior = PointPrior::new(0.7)?.into();
    /// let predictive = (coin * effect).predictive();
    /// let exactly_21 = predictive.function(21.0)?;
    /// let at_least_21 = predictive.probability_between(Some(21.0), None)?;
    /// assert!(at_least_21 > exactly_21);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn probability_between(
        &self,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Result<f64, IntegralError> {
        use crate::common::Family;
        let (mut lo, mut hi) = (
            lower.unwrap_or(f64::NEG_INFINITY),
            upper.unwrap_or(f64::INFINITY),
        );
        if lower.is_some_and(|x| !x.is_finite()) || upper.is_some_and(|x| !x.is_finite()) || lo > hi
        {
            return Err(IntegralError::InvalidBounds(lo, hi));
        }

        let Model {
            mut likelihood,
            prior,
        } = self.0;
        // The stored observation is a placeholder. Validate the design itself.
        likelihood.update_observation(0.0);
        let (prior_lo, prior_hi) = prior.range_or_default();
        prior.validate()?;
        match likelihood {
            Likelihood::Binomial(l) => {
                likelihood.validate()?;
                for bound in [prior_lo, prior_hi] {
                    if !(0.0..=1.0).contains(&bound) {
                        return Err(LikelihoodError::InvalidProbability(bound).into());
                    }
                }
                lo = lo.ceil().max(0.0);
                hi = hi.floor().min(l.trials);
                if lo > hi {
                    return Ok(0.0);
                }
                if lo == 0.0 && hi == l.trials {
                    return Ok(1.0);
                }
            }
            Likelihood::Normal(_) | Likelihood::NoncentralD(_) | Likelihood::NoncentralD2(_) => {
                likelihood.validate()?;
                if lo == hi {
                    return Ok(0.0);
                }
                if lower.is_none() && upper.is_none() {
                    return Ok(1.0);
                }
            }
            _ => {
                return Err(IntegralError::UnsupportedPredictiveRegion(
                    likelihood.family(),
                ));
            }
        }

        let conditional = |theta| -> Result<f64, IntegralError> {
            let ln_mass =
                conditional_ln_mass(likelihood, theta, lo, hi).map_err(LikelihoodError::from)?;
            if ln_mass.is_nan() {
                return Err(rmath::IntegrationError::NanValueEncountered.into());
            }
            Ok(ln_mass)
        };
        if let Prior::Point(point) = prior {
            return Ok(conditional(point.point)?.exp().min(1.0));
        }

        // Put quadrature windows at both edges, where the conditional
        // probability transitions, as well as at the prior's peak.
        let edges = [lo, hi].into_iter().filter(|x| x.is_finite()).map(|x| {
            let mut at_edge = likelihood;
            at_edge.update_observation(x);
            at_edge.peak_hint()
        });
        let ln_prior = prior.ln_kernel()?;
        let ln_mass = ln_integrate_kernel(
            |theta| -> Result<_, IntegralError> { Ok(ln_prior(theta)? + conditional(theta)?) },
            prior_lo,
            prior_hi,
            edges.chain(prior.peak_hint()),
            None,
        )?;
        Ok(ln_mass.exp().min(1.0))
    }
}

fn conditional_ln_mass(likelihood: Likelihood, theta: f64, lo: f64, hi: f64) -> rmath::Result<f64> {
    use rmath::integration::truncated_ln_normalization;
    let (scale, df) = match likelihood {
        Likelihood::Normal(l) => {
            return truncated_ln_normalization(
                lo,
                hi,
                |x, lower| rmath::pnorm(x, theta, l.se, lower, true),
                |x| rmath::dnorm(x, theta, l.se, true),
            );
        }
        Likelihood::Binomial(l) => {
            if lo == hi {
                return rmath::dbinom(lo, l.trials, theta, true);
            }
            let tail = |k, lower| rmath::pbinom(k, l.trials, theta, lower, true);
            if lo == 0.0 {
                return tail(hi, true);
            }
            if hi == l.trials {
                return tail(lo - 1.0, false);
            }
            let left = tail(lo - 1.0, true)?;
            let (big, small) = if left <= -std::f64::consts::LN_2 {
                (tail(hi, true)?, left)
            } else {
                (tail(lo - 1.0, false)?, tail(hi, false)?)
            };
            if big == f64::NEG_INFINITY {
                return Ok(big);
            }
            return Ok(big + (-(small - big).exp_m1()).ln());
        }
        Likelihood::NoncentralD(l) => (l.effective_n().sqrt(), l.to_noncentral_t().df),
        Likelihood::NoncentralD2(l) => (l.effective_n().sqrt(), l.to_noncentral_t().df),
        _ => unreachable!("only called for supported predictive regions"),
    };
    // Transform both bounds to the t scale before integrating.
    truncated_ln_normalization(
        lo * scale,
        hi * scale,
        |t, lower| rmath::pnt(t, df, theta * scale, lower, true),
        |t| rmath::dnt(t, df, theta * scale, true),
    )
}

impl Mul<Prior> for Likelihood {
    type Output = Model;
    /// Creates a model from a likelihood and a prior.
    fn mul(self, prior: Prior) -> Model {
        Model {
            prior,
            likelihood: self,
        }
    }
}

impl Mul<Likelihood> for Prior {
    type Output = Model;
    /// Creates a model from a prior and a likelihood.
    fn mul(self, likelihood: Likelihood) -> Model {
        likelihood * self
    }
}

impl Range for Posterior {
    fn range(&self) -> (Option<f64>, Option<f64>) {
        self.model.range()
    }
    fn default_range(&self) -> (f64, f64) {
        self.model.default_range()
    }
}

impl Integrate<IntegralError, IntegralError> for Posterior {
    fn integrate(&self, lb: Option<f64>, ub: Option<f64>) -> Result<f64, IntegralError> {
        Ok((self.model.ln_integrate(lb, ub)? - self.ln_constant).exp())
    }
    fn integral(&self) -> Result<Auc, IntegralError> {
        Ok(Auc::from_ln(
            self.model.ln_integrate(None, None)? - self.ln_constant,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Integrates a plain (non-log) function with the model's kernel.
    fn integrate_fn(
        f: impl Fn(f64) -> Result<f64, IntegralError>,
        lower: f64,
        upper: f64,
    ) -> Result<f64, IntegralError> {
        Ok(ln_integrate_kernel(
            |x| Ok::<_, IntegralError>(f(x)?.ln()),
            lower,
            upper,
            [],
            None,
        )?
        .exp())
    }

    #[test]
    fn predictive_effect_size_jacobians_preserve_kernels() {
        let prior: Prior = PointPrior::new(0.0).unwrap().into();
        for (likelihood, jacobian) in [
            (
                Likelihood::from(NoncentralDLikelihood::new(0.2, 25.0).unwrap()),
                5.0,
            ),
            (
                Likelihood::from(NoncentralD2Likelihood::new(0.2, 20.0, 30.0).unwrap()),
                12.0_f64.sqrt(),
            ),
        ] {
            let model = likelihood * prior;
            let kernel = likelihood.function(0.0).unwrap();
            assert_relative_eq!(model.integral().unwrap().value, kernel);
            assert_relative_eq!(model.predictive().function(0.2).unwrap(), kernel * jacobian);
            assert_relative_eq!(
                model.predictive().function(&[0.2][..]).unwrap()[0].unwrap(),
                kernel * jacobian
            );
            let predictive = model.predictive();
            let area = integrate_fn(|x| predictive.function(x), -10.0, 10.0).unwrap();
            assert_relative_eq!(area, 1.0, epsilon = 1e-7);
        }
    }

    #[test]
    fn large_noncentral_t_statistics_integrate_exactly() {
        // Formerly rejected with "requires reparameterization".
        let likelihood: Likelihood = NoncentralTLikelihood::new(20.0, 20.0).unwrap().into();
        let model = likelihood * Prior::from(CauchyPrior::new(0.0, 0.7, (None, None)).unwrap());
        let value = model.integral().unwrap().value;
        assert!(value.is_finite() && value > 0.0);
        assert_relative_eq!(
            model.predictive().function(20.0).unwrap(),
            value,
            epsilon = 1e-12
        );
    }

    #[test]
    fn density_errors_are_not_zero_mass() {
        let error = ln_integrate_kernel(
            |_| Err(IntegralError::DegeneratePosterior(0.0)),
            0.0,
            1.0,
            [],
            None,
        )
        .unwrap_err();
        assert!(matches!(
            IntegralError::from(error),
            IntegralError::DegeneratePosterior(_)
        ));
    }

    #[test]
    fn supplied_log_likelihood_matches_scalar_integration() {
        let likelihood = Likelihood::from(NormalLikelihood::new(0.5, 0.2).unwrap());
        let evaluate = |x| likelihood.ln_function(x);
        for prior in [
            Prior::from(NormalPrior::new(0.0, 1.0, (Some(-1.0), Some(2.0))).unwrap()),
            Prior::from(PointPrior::new(0.25).unwrap()),
        ] {
            let model = likelihood * prior;
            let supplied = model.integral_with(evaluate).unwrap();
            let scalar = model.integral().unwrap();
            assert_eq!(supplied.log_value.to_bits(), scalar.log_value.to_bits());
            let bounded = model
                .ln_integrate_with(Some(0.0), Some(1.0), evaluate)
                .unwrap();
            assert_eq!(
                bounded.exp().to_bits(),
                model.integrate(Some(0.0), Some(1.0)).unwrap().to_bits()
            );
        }
    }

    #[test]
    fn point_posterior_and_bounded_model_integrals() {
        let likelihood: Likelihood = NormalLikelihood::new(0.0, 1.0).unwrap().into();
        let model = likelihood * Prior::from(PointPrior::new(0.5).unwrap());
        let posterior = model.posterior().unwrap();
        assert_eq!(posterior.integral().unwrap().value, 1.0);
        assert_eq!(posterior.integrate(Some(0.5), Some(0.5)).unwrap(), 1.0);
        assert_eq!(posterior.integrate(Some(0.6), None).unwrap(), 0.0);
        assert_eq!(model.integrate(Some(-1.0), Some(0.0)).unwrap(), 0.0);
        let model = likelihood * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap());
        assert_relative_eq!(
            model.integrate(None, Some(0.0)).unwrap(),
            model.integral().unwrap().value / 2.0,
            epsilon = 1e-10
        );
        assert!(matches!(
            model.integrate(Some(1.0), Some(-1.0)),
            Err(IntegralError::InvalidBounds(..))
        ));
        assert!(matches!(
            model.integrate(Some(f64::NAN), None),
            Err(IntegralError::InvalidBounds(..))
        ));
    }

    #[test]
    fn posterior_of_massless_model_is_an_error() {
        // A variance ratio is positive, so a prior on negative values has no mass.
        let model = Likelihood::from(VarianceRatioLikelihood::new(1.5, 9.0).unwrap())
            * Prior::from(UniformPrior::new(-2.0, -1.0).unwrap());
        assert!(matches!(
            model.posterior(),
            Err(IntegralError::DegeneratePosterior(_))
        ));
        assert_eq!(model.ln_integrate(None, None).unwrap(), f64::NEG_INFINITY);
    }

    #[test]
    fn point_prior_marginals_keep_their_log_when_they_underflow() {
        let model = Likelihood::from(NormalLikelihood::new(1e100, 1.0).unwrap())
            * Prior::from(PointPrior::new(0.0).unwrap());
        let auc = model.integral().unwrap();
        assert_eq!(auc.value, 0.0);
        let expected = -0.5 * 1e200 - 0.5 * (2.0 * std::f64::consts::PI).ln();
        assert_relative_eq!(auc.log_value, expected, max_relative = 1e-15);
        // The posterior is still a valid point mass.
        let posterior = model.posterior().unwrap();
        assert_eq!(posterior.integrate(Some(-1.0), Some(1.0)).unwrap(), 1.0);
    }

    #[test]
    fn marginals_match_normal_normal_closed_form_in_log_space() {
        // N(x; m, se) * N(x; 0, sd) integrates to N(m; 0, sqrt(se^2 + sd^2)).
        // Compared on the log scale, so marginals far below f64's range count.
        for mean in [
            -35.0, -8.0, 0.0, 0.5, 2.0, 3.0, 8.0, 15.0, 25.0, 35.0, 60.0, 1e3,
        ] {
            for (se, sd) in [
                (1.0, 1.0),
                (0.2, 10.0),
                (0.05, 1.0),
                (1.0, 0.05),
                (0.01, 10.0),
                (0.001, 1.0),
                (1e-4, 100.0),
            ] {
                let likelihood: Likelihood = NormalLikelihood::new(mean, se).unwrap().into();
                let prior: Prior = NormalPrior::new(0.0, sd, (None, None)).unwrap().into();
                let want = rmath::dnorm(mean, 0.0, f64::hypot(se, sd), true).unwrap();
                let got = (likelihood * prior).integral().unwrap().log_value;
                assert!(
                    (got - want).abs() < 1e-7 * want.abs().max(1.0),
                    "mean={mean} se={se} sd={sd}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn bayes_factors_with_underflowing_marginals() {
        // N(m, 1) likelihood: H1 = N(0, 1) prior, H0 = point at 0.
        // log BF10 = ln N(m; 0, sqrt 2) - ln N(m; 0, 1) = m^2 / 4 - ln(2) / 2.
        for mean in [5.0, 40.0, 60.0, 100.0] {
            let likelihood: Likelihood = NormalLikelihood::new(mean, 1.0).unwrap().into();
            let h1 = (likelihood * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap()))
                .integral()
                .unwrap();
            let h0 = (likelihood * Prior::from(PointPrior::new(0.0).unwrap()))
                .integral()
                .unwrap();
            let want = mean * mean / 4.0 - std::f64::consts::LN_2 / 2.0;
            assert_relative_eq!(h1.log_value - h0.log_value, want, max_relative = 1e-10);
            if want < f64::MAX.ln() {
                // The f64 ratio is exact as long as the Bayes factor itself fits.
                assert_relative_eq!((h1 / h0).ln(), want, max_relative = 1e-10);
            }
        }
    }

    #[test]
    fn posteriors_of_extreme_models() {
        // N(60, 1) likelihood x N(0, 1) prior: posterior N(30, 1/sqrt 2), while
        // the marginal is ~1e-391.
        let model = Likelihood::from(NormalLikelihood::new(60.0, 1.0).unwrap())
            * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap());
        assert_eq!(model.integral().unwrap().value, 0.0);
        let posterior = model.posterior().unwrap();
        assert_relative_eq!(posterior.integral().unwrap().value, 1.0, epsilon = 1e-9);
        assert_relative_eq!(
            posterior.integrate(None, Some(30.0)).unwrap(),
            0.5,
            epsilon = 1e-9
        );
        assert_relative_eq!(
            posterior.function(30.0).unwrap(),
            1.0 / std::f64::consts::PI.sqrt(),
            max_relative = 1e-9
        );
    }

    #[test]
    fn beta_and_beta_prime_priors_truncated_far_into_a_tail() {
        // Beta(5, 1) truncated to [0, 1e-70]: mass (1e-70)^5, which underflows.
        // R: pbeta(1e-70, 5, 1, log.p = TRUE).
        let ln_mass = -805.904_782_547_916;
        let beta = BetaPrior::new(5.0, 1.0, (None, Some(1e-70))).unwrap();
        assert_relative_eq!(beta.ln_normalize().unwrap(), ln_mass, max_relative = 1e-12);
        // Density at x is 5 x^4 / mass.
        let x = 5e-71_f64;
        assert_relative_eq!(
            beta.ln_function(x).unwrap(),
            5.0_f64.ln() + 4.0 * x.ln() - ln_mass,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            Prior::from(beta).integral().unwrap().value,
            1.0,
            epsilon = 1e-8
        );

        // BetaPrime(3, 3) truncated to [1e200, inf): P(X > 1e200) is the
        // Beta(3, 3) lower tail at ~1e-200. R: pbeta(1e-200, 3, 3, log.p = TRUE).
        let ln_mass = -1_379.248_470_703_433_4;
        let beta_prime = BetaPrimePrior::new(3.0, (Some(1e200), None)).unwrap();
        assert_relative_eq!(
            beta_prime.ln_normalize().unwrap(),
            ln_mass,
            max_relative = 1e-12
        );
        assert_relative_eq!(
            Prior::from(beta_prime).integral().unwrap().value,
            1.0,
            epsilon = 1e-7
        );

        // A likelihood in that tail sees an ordinary, finite marginal.
        let model =
            Likelihood::from(BinomialLikelihood::new(0.0, 10.0).unwrap()) * Prior::from(beta);
        let value = model.integral().unwrap().value;
        assert!(value.is_finite() && value > 0.0);
    }

    #[test]
    fn priors_truncated_far_into_a_tail() {
        // N(0, 1) truncated to [40, inf): mass Q(40) = exp(-804.608...), which
        // underflows. R: pnorm(40, lower.tail = FALSE, log.p = TRUE).
        let ln_mass = -804.608_442_013_753_8;
        let prior = NormalPrior::new(0.0, 1.0, (Some(40.0), None)).unwrap();
        assert_relative_eq!(prior.ln_normalize().unwrap(), ln_mass, max_relative = 1e-14);
        let ln_phi_41 = -0.5 * 41.0 * 41.0 - 0.5 * (2.0 * std::f64::consts::PI).ln();
        assert_relative_eq!(
            prior.ln_function(41.0).unwrap(),
            ln_phi_41 - ln_mass,
            max_relative = 1e-12
        );
        let prior: Prior = prior.into();
        assert_relative_eq!(prior.integral().unwrap().value, 1.0, epsilon = 1e-8);

        // A likelihood centred in that tail sees an ordinary marginal.
        let model = Likelihood::from(NormalLikelihood::new(40.5, 0.1).unwrap()) * prior;
        let value = model.integral().unwrap().value;
        assert!(value.is_finite() && value > 0.0);

        // Cauchy and Student-t far tails go through the same log path.
        for prior in [
            Prior::from(CauchyPrior::new(0.0, 1.0, (Some(1e10), Some(2e10))).unwrap()),
            StudentTPrior::new(0.0, 1.0, 3.0, (Some(1e6), None))
                .unwrap()
                .into(),
        ] {
            assert_relative_eq!(prior.integral().unwrap().value, 1.0, epsilon = 1e-7);
        }
    }

    #[test]
    fn sharp_likelihood_posterior_is_centred() {
        let model = Likelihood::from(NormalLikelihood::new(8.0, 0.01).unwrap())
            * Prior::from(NormalPrior::new(0.0, 10.0, (None, None)).unwrap());
        let posterior = model.posterior().unwrap();
        assert_relative_eq!(
            posterior.integrate(None, Some(8.0)).unwrap(),
            0.5,
            epsilon = 1e-3
        );
        assert_relative_eq!(posterior.integral().unwrap().value, 1.0, epsilon = 1e-9);
    }

    #[test]
    fn sharp_likelihoods_under_heavy_tailed_priors() {
        // With se = 1e-3 the likelihood is ~ a delta at 8, so the marginal is
        // the prior density at 8 (to O(se^2)).
        let likelihood: Likelihood = NormalLikelihood::new(8.0, 1e-3).unwrap().into();
        for prior in [
            Prior::from(CauchyPrior::new(0.0, 1.0, (None, None)).unwrap()),
            StudentTPrior::new(0.0, 1.0, 3.0, (None, None))
                .unwrap()
                .into(),
            NormalPrior::new(0.0, 10.0, (Some(0.0), None))
                .unwrap()
                .into(),
            UniformPrior::new(0.0, 20.0).unwrap().into(),
        ] {
            let got = (likelihood * prior).integral().unwrap().value;
            assert_relative_eq!(got, prior.function(8.0).unwrap(), max_relative = 1e-5);
        }
    }

    #[test]
    fn batched_bayes_factors_match_independent_integrations() {
        let null: Prior = PointPrior::new(0.0).unwrap().into();
        let alternatives: Vec<Option<Prior>> = vec![
            Some(NormalPrior::new(0.0, 0.7, (None, None)).unwrap().into()),
            Some(
                CauchyPrior::new(0.0, 0.7, (Some(0.0), None))
                    .unwrap()
                    .into(),
            ),
            Some(
                StudentTPrior::new(0.0, 0.7, 4.0, (None, None))
                    .unwrap()
                    .into(),
            ),
        ];
        let likelihoods = [
            Likelihood::from(NoncentralDLikelihood::new(0.48, 40.0).unwrap()),
            Likelihood::from(NormalLikelihood::new(0.48, 1.0 / 40.0_f64.sqrt()).unwrap()),
        ];

        for likelihood in likelihoods {
            let expected: Vec<_> = alternatives
                .iter()
                .map(|&prior| {
                    ((likelihood * prior.unwrap())
                        .ln_integrate(None, None)
                        .unwrap()
                        - (likelihood * null).ln_integrate(None, None).unwrap())
                    .exp()
                })
                .collect();
            let actual = bayesfactors(likelihood, &alternatives, null).unwrap();
            for (actual, expected) in actual.iter().zip(expected) {
                assert_relative_eq!(actual.unwrap(), expected, max_relative = 1e-12);
            }
        }
    }

    #[test]
    fn model_round_trips_through_json() {
        let model = Likelihood::from(NormalLikelihood::new(0.5, 0.2).unwrap())
            * Prior::from(NormalPrior::new(0.0, 1.0, (None, None)).unwrap());
        let json = serde_json::to_string(&model).unwrap();
        let back: Model = serde_json::from_str(&json).unwrap();
        assert_eq!(back, model);
    }
}

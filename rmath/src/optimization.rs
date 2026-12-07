//! Bounded scalar optimization.

use std::cell::RefCell;

use argmin::core::{CostFunction, Error, Executor, State, TerminationReason};
use argmin::solver::brent::BrentRoot;
use argmin::solver::goldensectionsearch::GoldenSectionSearch;

// argmin evaluates costs through a shared reference; callers may cache evaluations.
struct Cost<F>(RefCell<F>);

impl<F: FnMut(f64) -> Result<f64, Error>> CostFunction for Cost<F> {
    type Param = f64;
    type Output = f64;

    fn cost(&self, x: &f64) -> Result<f64, Error> {
        self.0.borrow_mut()(*x)
    }
}

/// Search a finite interval for the maximum of a unimodal function.
/// Returns (position, value), or None if the solver cannot produce a point.
/// Errors from the objective propagate with their original type.
pub fn golden_section_max<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    a: f64,
    b: f64,
    tolerance: f64,
) -> Result<Option<(f64, f64)>, E> {
    // argmin measures the bracket relative to the sum of the interior points'
    // magnitudes. Bounding that sum by 2 * max(|a|, |b|) preserves the
    // requested absolute accuracy, down to floating-point resolution.
    let relative = (0.5 * tolerance / a.abs().max(b.abs())).max(f64::EPSILON);
    let Ok(solver) = GoldenSectionSearch::new(a, b).and_then(|s| s.with_tolerance(relative)) else {
        return Ok(None);
    };
    let mut failure = None;
    let cost = Cost(RefCell::new(|x| {
        f(x).map(|y| -y).map_err(|err| {
            failure = Some(err);
            Error::msg("objective evaluation failed")
        })
    }));
    let result = Executor::new(cost, solver)
        .configure(|s| s.param(a.midpoint(b)).max_iters(100))
        .timer(false)
        .run()
        .ok()
        .and_then(|result| result.state.param.map(|x| (x, -result.state.cost)));
    match failure {
        Some(err) => Err(err),
        None => Ok(result),
    }
}

/// Find a zero of a finite residual within a sign-changing bracket.
/// Returns None if evaluation fails or the solver does not converge.
pub fn brent_root(
    mut residual: impl FnMut(f64) -> Option<f64>,
    lower: f64,
    upper: f64,
    tolerance: f64,
) -> Option<f64> {
    let cost = Cost(RefCell::new(|x| {
        residual(x)
            .filter(|y| y.is_finite())
            .ok_or_else(|| Error::msg("invalid root residual"))
    }));
    let result = Executor::new(cost, BrentRoot::new(lower, upper, tolerance))
        .configure(|state| state.max_iters(128))
        .timer(false)
        .run()
        .ok()?;
    match result.state.get_termination_reason() {
        Some(TerminationReason::SolverConverged) => result.state.param,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagates_the_first_objective_error() {
        let mut calls = 0;
        let result = golden_section_max(
            |_| {
                calls += 1;
                if calls == 3 { Err(calls) } else { Ok(0.0) }
            },
            -1.0,
            1.0,
            0.0,
        );
        assert_eq!(result, Err(3));
        assert_eq!(calls, 3);
    }
}

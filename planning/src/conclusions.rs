//! Bayes-factor decision regions on the observation scale.

use rmath::optimization::brent_root;

use crate::Support;

/// Sorted decision boundaries, the support in each open interval, and the
/// inclusive decision at each boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct Conclusions {
    searched_window: (f64, f64),
    boundaries: Vec<f64>,
    supports: Vec<Support>,
    at_boundary: Vec<Support>,
}

impl Conclusions {
    /// Finite observation window actually searched. Crossings outside it
    /// are not located.
    pub fn searched_window(&self) -> (f64, f64) {
        self.searched_window
    }

    /// Critical observations in increasing order.
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// Decisions below, between and above the boundaries, in that order.
    pub fn supports(&self) -> &[Support] {
        &self.supports
    }

    /// Decision for an observation. Beyond the search window the outermost
    /// decision is extended.
    pub fn at(&self, observation: f64) -> Support {
        if observation.is_nan() {
            return Support::Inconclusive;
        }
        let i = self.boundaries.partition_point(|&edge| edge < observation);
        if self.boundaries.get(i) == Some(&observation) {
            self.at_boundary[i]
        } else {
            self.supports[i]
        }
    }

    fn new(first: Support, searched_window: (f64, f64)) -> Self {
        Self {
            searched_window,
            boundaries: Vec::new(),
            supports: vec![first],
            at_boundary: Vec::new(),
        }
    }

    fn transition(&mut self, edge: f64, at: Support, after: Support) {
        if self.supports.last() != Some(&after) || at != after {
            self.boundaries.push(edge);
            self.at_boundary.push(at);
            self.supports.push(after);
        }
    }

    pub(crate) fn find(
        score: impl Fn(f64) -> Option<f64>,
        edges: &[f64],
        cutoff: f64,
    ) -> Option<Self> {
        // Cache expensive marginal integrations, including repeated Brent endpoints.
        let mut cache = std::collections::HashMap::new();
        let mut value = |x: f64| {
            *cache
                .entry(x.to_bits())
                .or_insert_with(|| score(x).filter(|s| !s.is_nan()))
        };
        let lo = *edges.first()?;
        let hi = *edges.last()?;
        let mut samples = vec![(lo, value(lo)?)];
        // Keep the original grid intact. Each newly searched stretch adds
        // its own grid and shares one endpoint with its neighbour.
        for edge in edges.windows(2) {
            let (a, b) = (edge[0], edge[1]);
            if !(a < b && (b - a).is_finite()) {
                return None;
            }
            for i in 1..=64 {
                let x = if i == 64 {
                    b
                } else {
                    a + (b - a) * (i as f64 / 64.0)
                };
                samples.push((x, value(x)?));
            }
        }
        samples.dedup_by(|a, b| a.0 == b.0);
        if samples.len() < 3 {
            return None;
        }

        let mut peaks = Vec::new();
        for w in samples.windows(3) {
            let [(a, fa), (_, fb), (c, fc)] = [w[0], w[1], w[2]];
            // A coarse sample at a turning point can fall short of a threshold
            // even when the true extremum crosses it twice between grid points.
            let direction = if fb >= fa && fb >= fc && (fb > fa || fb > fc) && fb <= cutoff {
                1.0
            } else if fb <= fa && fb <= fc && (fb < fa || fb < fc) && fb >= -cutoff {
                -1.0
            } else {
                continue;
            };
            let (x, height) = rmath::optimization::golden_section_max(
                |x| value(x).map(|y| direction * y).ok_or(()),
                a,
                c,
                0.0,
            )
            .ok()??;
            if height > direction * fb {
                peaks.push((x, direction * height));
            }
        }
        samples.extend(peaks);
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut hits = Vec::new();
        let targets = if cutoff == 0.0 {
            &[0.0][..]
        } else {
            &[-cutoff, cutoff][..]
        };
        for &target in targets {
            let at = Support::of_log(target, cutoff);
            for &(x, y) in &samples {
                if y == target {
                    hits.push((x, at));
                }
            }
            for w in samples.windows(2) {
                let (a, b) = (w[0].1, w[1].1);
                if (a < target && b > target) || (b < target && a > target) {
                    hits.push((crossing(&mut value, w[0], w[1], target)?, at));
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits.dedup();
        let mut result = Self::new(
            Support::of_log(
                value(lo.midpoint(hits.first().map_or(hi, |h| h.0)))?,
                cutoff,
            ),
            (lo, hi),
        );
        for (i, &(edge, at)) in hits.iter().enumerate() {
            let next = hits.get(i + 1).map_or(hi, |h| h.0);
            if next == edge && i + 1 < hits.len() {
                return None;
            }
            let after = Support::of_log(value(edge.midpoint(next))?, cutoff);
            result.transition(edge, at, after);
        }
        // A resolved interval must also agree with the grid and extremum
        // samples inside it. Inclusive decisions at numerical roots are
        // assigned by the crossing itself.
        for (x, y) in samples {
            if result
                .boundaries
                .binary_search_by(|edge| edge.total_cmp(&x))
                .is_err()
                && result.at(x) != Support::of_log(y, cutoff)
            {
                return None;
            }
        }
        Some(result)
    }
}

fn crossing(
    value: &mut impl FnMut(f64) -> Option<f64>,
    mut left: (f64, f64),
    mut right: (f64, f64),
    target: f64,
) -> Option<f64> {
    // Find a finite bracket before calling Brent. A jump straight from one
    // infinity to the other does not establish a continuous crossing.
    while !left.1.is_finite() || !right.1.is_finite() {
        let x = left.0.midpoint(right.0);
        if x == left.0 || x == right.0 {
            return None;
        }
        let y = value(x)?;
        if y == target {
            return Some(x);
        }
        if (y < target) == (left.1 < target) {
            left = (x, y);
        } else {
            right = (x, y);
        }
    }
    let tolerance = 1e-14_f64.min((right.0 - left.0) * 1e-12);
    let x = brent_root(|x| value(x).map(|y| y - target), left.0, right.0, tolerance)?;
    ((value(x)? - target).abs() <= 1e-7).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Support::{H0, H1, Inconclusive};

    #[test]
    fn two_sided_curve_and_hidden_peak() {
        let found = Conclusions::find(|x| Some(x * x - 2.0), &[-3.0, 3.0], 1.0).unwrap();
        assert_eq!(found.supports(), [H1, Inconclusive, H0, Inconclusive, H1]);
        for (&x, exact) in found
            .boundaries()
            .iter()
            .zip([-3f64.sqrt(), -1.0, 1.0, 3f64.sqrt()])
        {
            assert!((x - exact).abs() < 1e-8);
        }
        let peak = |x: f64| 0.75 * (1.0 - ((x - 0.1) / 0.25).powi(2));
        let cutoff = 2f64.ln();
        assert!((0..65).all(|i| peak(-6.0 + 12.0 * i as f64 / 64.0) < cutoff));
        let found = Conclusions::find(|x| Some(peak(x)), &[-6.0, 6.0], cutoff).unwrap();
        assert_eq!(found.supports(), [H0, Inconclusive, H1, Inconclusive, H0]);
        assert_eq!(found.at(0.1), H1);
        for x in &found.boundaries()[1..3] {
            assert!((peak(*x) - cutoff).abs() < 1e-8);
        }
    }

    #[test]
    fn exact_ties_constant_decisions_and_tangencies() {
        let found = Conclusions::find(Some, &[-1.0, 1.0], 0.0).unwrap();
        assert_eq!(found.boundaries(), [0.0]);
        assert_eq!(found.at(0.0), H1);
        let constant = Conclusions::find(|_| Some(-1.0), &[-1.0, 1.0], 1.0).unwrap();
        assert!(constant.boundaries().is_empty());
        assert_eq!(constant.supports(), [H0]);
        let touch = Conclusions::find(|x| Some(1.0 - x * x), &[-1.0, 1.0], 1.0).unwrap();
        assert_eq!(touch.boundaries(), [0.0]);
        assert_eq!(touch.supports(), [Inconclusive, Inconclusive]);
        assert_eq!(touch.at(0.0), H1);
    }

    #[test]
    fn inconsistent_interval_is_unresolved() {
        // The grid misses this bump but the interval midpoint lands on it.
        let bump = |x: f64| Some((1.0 - (x - 5.0).abs() / 0.01).max(0.0));
        assert!(Conclusions::find(bump, &[0.0, 1.0, 10.0], 0.5).is_none());
    }

    #[test]
    fn invalid_or_discontinuous_brackets_are_unresolved() {
        assert!(Conclusions::find(|x| (x != 0.0).then_some(x), &[-1.0, 1.0], 0.1).is_none());
        assert!(
            Conclusions::find(
                |x| Some(if x < 0.123 { -2.0 } else { 2.0 }),
                &[-1.0, 1.0],
                1.0
            )
            .is_none()
        );
        let saturated = |x: f64| {
            Some(if x.abs() > 0.8 {
                f64::INFINITY.copysign(x)
            } else {
                x
            })
        };
        let found = Conclusions::find(saturated, &[-1.0, 1.0], 0.796).unwrap();
        assert_eq!(found.supports(), [H0, Inconclusive, H1]);
    }
}

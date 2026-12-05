//! Cumulative statistics for one group of participants.

/// Welford's running count, mean, and sum of squared deviations from the mean.
#[derive(Default, Debug)]
pub struct RunningStats {
    count: usize,
    mean: f64,
    sum_squared_deviations: f64,
}

impl RunningStats {
    /// Include one observation in the group's statistics.
    pub fn push(&mut self, observation: f64) {
        self.count += 1;
        let delta = observation - self.mean;
        self.mean += delta / self.count as f64;
        self.sum_squared_deviations += delta * (observation - self.mean);
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// The running mean, initialized to zero before the first observation.
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Unnormalized sum of squares about the current mean.
    pub fn sum_squared_deviations(&self) -> f64 {
        self.sum_squared_deviations
    }
}

/// One-sample Cohen's d relative to zero, using the sample standard deviation.
/// Returns NaN with fewer than two observations.
pub fn one_sample_d(group: &RunningStats) -> f64 {
    if group.count < 2 {
        return f64::NAN;
    }
    let sample_sd = (group.sum_squared_deviations / (group.count - 1) as f64).sqrt();
    group.mean / sample_sd
}

/// Two-sample Cohen's d (first mean minus second) using the pooled within-group
/// standard deviation. Returns NaN for an empty group or zero degrees of freedom.
pub fn two_sample_d(first: &RunningStats, second: &RunningStats) -> f64 {
    if first.count == 0 || second.count == 0 {
        return f64::NAN;
    }
    let df = (first.count - 1) as f64 + (second.count - 1) as f64;
    let pooled_sd = ((first.sum_squared_deviations + second.sum_squared_deviations) / df).sqrt();
    (first.mean - second.mean) / pooled_sd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standardized_differences_use_within_group_variance() {
        let mut first = RunningStats::default();
        let mut second = RunningStats::default();
        for x in [2., 4., 6.] {
            first.push(x);
        }
        for x in [0., 2.] {
            second.push(x);
        }
        assert_eq!(one_sample_d(&first), 2.);
        // The two groups contribute 8 and 2 to the pooled sum of squares.
        let expected = 3. / (10_f64 / 3.).sqrt();
        assert_eq!(two_sample_d(&first, &second), expected);
        assert_eq!(two_sample_d(&second, &first), -expected);
    }

    #[test]
    fn matches_batch_statistics_at_each_look() {
        let observations = [12., 8., 7., 9.];
        let mut stats = RunningStats::default();
        for (i, &x) in observations.iter().enumerate() {
            stats.push(x);
            let prefix = &observations[..=i];
            let mean = prefix.iter().sum::<f64>() / prefix.len() as f64;
            let ss = prefix.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
            assert_eq!(stats.count(), prefix.len());
            assert_eq!(stats.mean(), mean);
            assert_eq!(stats.sum_squared_deviations(), ss);
        }
    }
}

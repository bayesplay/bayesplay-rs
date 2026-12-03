//! Seeded random draws for study simulations.

/// A seeded random number generator.
///
/// Reuse the seed and sequence of calls to replay a simulation on the same build.
///
/// ```
/// use planning::Rng;
///
/// let mut a = Rng::new(7);
/// let mut b = Rng::new(7);
/// assert_eq!(a.uniform(), b.uniform());
/// assert_eq!(a.normal(), b.normal());
/// ```
#[derive(Clone, Debug)]
pub struct Rng {
    source: fastrand::Rng,
    /// The second of the pair of normal numbers that are made together.
    spare: Option<f64>,
}

impl Rng {
    /// A generator that gives the same numbers every time it is started from `seed`.
    pub fn new(seed: u64) -> Self {
        Rng {
            source: fastrand::Rng::with_seed(seed),
            spare: None,
        }
    }

    /// A number from 0 up to, but not including, 1.
    pub fn uniform(&mut self) -> f64 {
        self.source.f64()
    }

    /// A number from the standard normal distribution.
    pub fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        // Box and Muller's transformation of two uniform numbers into two normal ones.
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * self.uniform();
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// A number from the chi-squared distribution with `df` degrees of freedom:
    /// the sum of that many squared standard normal numbers, drawn in one go.
    pub fn chi_squared(&mut self, df: u64) -> f64 {
        match df {
            0 => 0.0,
            1 => self.normal().powi(2),
            _ => 2.0 * self.gamma(df as f64 / 2.0),
        }
    }

    /// A number from the gamma distribution with a shape of at least 1 and a
    /// scale of 1, by Marsaglia and Tsang's method.
    fn gamma(&mut self, shape: f64) -> f64 {
        debug_assert!(shape >= 1.0);
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.normal();
            let v = (1.0 + c * z).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = 1.0 - self.uniform();
            // Keep the small log correction accurate at large degrees of freedom.
            let delta = v - 1.0;
            if u.ln() < 0.5 * z * z + d * (delta.ln_1p() - delta) {
                return d * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moments(draws: impl Iterator<Item = f64>) -> (f64, f64) {
        let values: Vec<f64> = draws.collect();
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, variance)
    }

    #[test]
    fn the_same_seed_gives_the_same_numbers() {
        let draw = |seed| {
            let mut rng = Rng::new(seed);
            (0..5)
                .map(|_| (rng.uniform(), rng.normal(), rng.chi_squared(7)))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }

    #[test]
    fn draws_have_the_moments_of_their_distributions() {
        const N: usize = 200_000;
        let mut rng = Rng::new(2026);
        let (mean, variance) = moments((0..N).map(|_| rng.uniform()));
        assert!((mean - 0.5).abs() < 0.003 && (variance - 1.0 / 12.0).abs() < 0.001);
        let (mean, variance) = moments((0..N).map(|_| rng.normal()));
        assert!(mean.abs() < 0.01 && (variance - 1.0).abs() < 0.01);
        // A chi-squared number has a mean of its degrees of freedom, and twice that for a variance.
        for df in [1u64, 2, 3, 9, 250] {
            let (mean, variance) = moments((0..N).map(|_| rng.chi_squared(df)));
            let df = df as f64;
            assert!((mean / df - 1.0).abs() < 0.02, "df {df}: mean {mean}");
            assert!(
                (variance / (2.0 * df) - 1.0).abs() < 0.04,
                "df {df}: variance {variance}"
            );
        }
        assert_eq!(rng.chi_squared(0), 0.0);
    }
}

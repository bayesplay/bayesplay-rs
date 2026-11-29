//! `Model::ln_integrate` on random models.
//!
//! * `random_ln_marginals_match_reference`: 400 seeded random likelihood x
//!   prior models (`data/random_models.csv`, from
//!   `validation/python/random_models_reference.py`) against high-precision mpmath
//!   references. Unlike `marginals_reference.rs`, nobody chose these
//!   parameters, so they exercise the integrator's heuristics on combinations
//!   that weren't anticipated.
//! * `realistic_random_models_are_finite_and_split_consistently`: 3000 more
//!   models over realistic ranges, without references. Every marginal must be
//!   a finite number (no error, no NaN), and splitting the range at a random
//!   point must give the same total: a piece that misses mass (e.g. a tail
//!   next to a skewed peak) shows up as a mismatch.
//! * `extreme_random_models_never_return_nan_or_infinity`: 3000 models over
//!   far wider ranges, which must never panic or return NaN or a silent
//!   infinity (an explicit error is allowed there).

use bayesplay::prelude::*;

const FIXTURE: &str = include_str!("data/random_models.csv");

/// Error in the log marginal, relative to |ln m| where that exceeds 1.
/// Measured worst: 2.6e-11 (binomial, n = 619132, where ln C(n, k) ~ 4e5 so
/// double rounding of the log likelihood alone is ~1e-10 absolute); every
/// other family was within 5e-12.
const LN_MARGINAL_TOLERANCE: f64 = 3e-10;

fn bound(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

fn build(fields: &[&str]) -> Model {
    let n = |i: usize| -> f64 {
        fields[i]
            .parse()
            .unwrap_or_else(|_| panic!("bad number {:?}", fields[i]))
    };
    let (l1, l2, l3) = (n(1), n(2), n(3));
    let likelihood: Likelihood = match fields[0] {
        "normal" => NormalLikelihood::new(l1, l2).unwrap().into(),
        "student_t" => StudentTLikelihood::new(l1, l2, l3).unwrap().into(),
        "noncentral_t" => NoncentralTLikelihood::new(l1, l2).unwrap().into(),
        "noncentral_d" => NoncentralDLikelihood::new(l1, l2).unwrap().into(),
        "noncentral_d2" => NoncentralD2Likelihood::new(l1, l2, l3).unwrap().into(),
        "binomial" => BinomialLikelihood::new(l1, l2).unwrap().into(),
        "variance_ratio" => VarianceRatioLikelihood::new(l1, l2).unwrap().into(),
        other => panic!("unknown likelihood {other}"),
    };
    let (p1, p2, p3, range) = (n(5), n(6), n(7), (bound(n(8)), bound(n(9))));
    let prior: Prior = match fields[4] {
        "normal" => NormalPrior::new(p1, p2, range).unwrap().into(),
        "cauchy" => CauchyPrior::new(p1, p2, range).unwrap().into(),
        "student_t" => StudentTPrior::new(p1, p2, p3, range).unwrap().into(),
        "uniform" => UniformPrior::new(p1, p2).unwrap().into(),
        "point" => PointPrior::new(p1).unwrap().into(),
        "beta" => BetaPrior::new(p1, p2, range).unwrap().into(),
        "beta_prime" => BetaPrimePrior::new(p1, range).unwrap().into(),
        other => panic!("unknown prior {other}"),
    };
    likelihood * prior
}

#[test]
fn random_ln_marginals_match_reference() {
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("likelihood,l1,l2,l3,prior,p1,p2,p3,lower,upper,ln_marginal")
    );
    let mut count = 0;
    let failures: Vec<String> = lines
        .filter_map(|line| {
            count += 1;
            let fields: Vec<&str> = line.split(',').collect();
            let want: f64 = fields[10].parse().unwrap();
            let got = build(&fields).ln_integrate(None, None);
            let error = got.as_ref().map(|g| (g - want).abs()).unwrap_or(f64::NAN);
            // Written so that a NaN (or an error) fails.
            let ok = error <= LN_MARGINAL_TOLERANCE * want.abs().max(1.0);
            (!ok).then(|| format!("{line}: {got:?} (error {error:.2e})"))
        })
        .collect();
    assert_eq!(count, 400);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A small seeded generator (xorshift64*), so the robustness test needs no
/// dependency and always draws the same models.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.uniform(lo.ln(), hi.ln()).exp()
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Parameter ranges for the random models.
#[derive(Clone, Copy, PartialEq)]
enum Ranges {
    /// What an analysis could plausibly use: prior and likelihood scales
    /// within 1e3 of each other, at most ~1e3 widths apart, beta shapes of
    /// at least 0.5.
    Realistic,
    /// Far wider: scale mismatches of 1e7, separations of 1e8 widths, shapes
    /// of 0.01. Some of these cannot be computed in double precision at all
    /// (e.g. most of a Beta(565, 0.013) prior's mass lies between 1 and the
    /// largest double below 1).
    Extreme,
}

/// A random model, a sensible place to split its range (around the
/// likelihood's peak), and the floating-point floor on its relative accuracy:
/// with the narrowest feature of width w at |x|, adjacent doubles are
/// eps |x| apart, which misplaces every quadrature node by up to eps |x| / w
/// of a width.
fn random_model(rng: &mut Rng, ranges: Ranges) -> (Model, f64, f64) {
    let extreme = ranges == Ranges::Extreme;
    let wide = |rng: &mut Rng, lo: f64, hi: f64, xlo: f64, xhi: f64| {
        if extreme {
            rng.log_uniform(xlo, xhi)
        } else {
            rng.log_uniform(lo, hi)
        }
    };
    let span = if extreme { 1e3 } else { 100.0 };
    let (likelihood, centre, width, support): (Likelihood, f64, f64, u8) = match rng.pick(7) {
        0 => {
            let (mean, se) = (rng.uniform(-span, span), wide(rng, 1e-3, 1e2, 1e-6, 1e4));
            (NormalLikelihood::new(mean, se).unwrap().into(), mean, se, 0)
        }
        1 => {
            let (mean, sd) = (rng.uniform(-span, span), wide(rng, 1e-3, 1e2, 1e-6, 1e4));
            let df = wide(rng, 1.0, 1e4, 1.0, 1e6);
            (
                StudentTLikelihood::new(mean, sd, df).unwrap().into(),
                mean,
                sd,
                0,
            )
        }
        2 => {
            let t = if extreme {
                rng.uniform(-200.0, 200.0)
            } else {
                rng.uniform(-40.0, 40.0)
            };
            let df = wide(rng, 1.0, 1e5, 1.0, 1e7);
            (NoncentralTLikelihood::new(t, df).unwrap().into(), t, 1.0, 0)
        }
        3 => {
            let d = if extreme {
                rng.uniform(-5.0, 5.0)
            } else {
                rng.uniform(-3.0, 3.0)
            };
            let n = wide(rng, 2.0, 1e5, 2.0, 1e7).round();
            (
                NoncentralDLikelihood::new(d, n).unwrap().into(),
                d,
                n.sqrt().recip(),
                0,
            )
        }
        4 => {
            let d = if extreme {
                rng.uniform(-5.0, 5.0)
            } else {
                rng.uniform(-3.0, 3.0)
            };
            let n1 = wide(rng, 2.0, 1e4, 2.0, 1e6).round();
            let n2 = wide(rng, 2.0, 1e4, 2.0, 1e6).round();
            let n = n1 * n2 / (n1 + n2);
            (
                NoncentralD2Likelihood::new(d, n1, n2).unwrap().into(),
                d,
                n.sqrt().recip(),
                0,
            )
        }
        5 => {
            let n = wide(rng, 1.0, 1e5, 1.0, 1e7).round().max(1.0);
            let k = match rng.pick(4) {
                0 => 0.0,
                1 => n,
                _ => rng.uniform(0.0, n).round(),
            };
            let p = k / n;
            let width = ((p * (1.0 - p)).max(1.0 / n) / n).sqrt();
            (BinomialLikelihood::new(k, n).unwrap().into(), p, width, 1)
        }
        _ => {
            let u = wide(rng, 1e-2, 1e2, 1e-4, 1e4);
            let df = wide(rng, 1.0, 1e4, 1.0, 1e6);
            (
                VarianceRatioLikelihood::new(u, df).unwrap().into(),
                u,
                u * (2.0 / df).sqrt(),
                2,
            )
        }
    };
    let truncate = rng.uniform(0.0, 1.0) < 0.4;
    let (mut narrowest, mut farthest) = (width, centre.abs());
    let prior: Prior = match support {
        0 => {
            let scale = if extreme {
                rng.log_uniform(1e-4, 1e3)
            } else {
                width * rng.log_uniform(1e-3, 1e3)
            };
            // Prior centre up to ~1e3 times the larger width from the data.
            let separation = rng.log_uniform(1e-3, 1e3);
            let location = centre + rng.uniform(-1.0, 1.0) * separation * width.max(scale);
            narrowest = narrowest.min(scale);
            farthest = farthest.max(location.abs());
            let range = if truncate {
                let z = rng.uniform(-5.0, 5.0);
                match rng.pick(3) {
                    0 => (Some(location + z * scale), None),
                    1 => (None, Some(location + z * scale)),
                    _ => {
                        let gap = rng.log_uniform(1e-4, 10.0) * scale;
                        narrowest = narrowest.min(gap);
                        (Some(location + z * scale), Some(location + z * scale + gap))
                    }
                }
            } else {
                (None, None)
            };
            match rng.pick(4) {
                0 => NormalPrior::new(location, scale, range).unwrap().into(),
                1 => CauchyPrior::new(location, scale, range).unwrap().into(),
                2 => StudentTPrior::new(location, scale, rng.log_uniform(1.01, 1e3), range)
                    .unwrap()
                    .into(),
                _ => UniformPrior::new(location - scale, location + scale)
                    .unwrap()
                    .into(),
            }
        }
        1 => {
            let range = if truncate {
                let (a, b) = (rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0));
                (Some(a.min(b)), Some(a.max(b).max(a.min(b) + 1e-9)))
            } else {
                (None, None)
            };
            let (alpha, beta) = if extreme {
                (rng.log_uniform(0.01, 1e4), rng.log_uniform(0.01, 1e4))
            } else {
                (rng.log_uniform(0.5, 1e3), rng.log_uniform(0.5, 1e3))
            };
            BetaPrior::new(alpha, beta, range).unwrap().into()
        }
        _ => {
            let range = if truncate {
                let (lo, hi) = if extreme { (1e-8, 1e8) } else { (1e-3, 1e3) };
                let (a, b) = (rng.log_uniform(lo, hi), rng.log_uniform(lo, hi));
                (Some(a.min(b)), Some(a.max(b) * 1.01))
            } else {
                (None, None)
            };
            let alpha = if extreme {
                rng.log_uniform(0.01, 1e3)
            } else {
                rng.log_uniform(0.5, 1e2)
            };
            BetaPrimePrior::new(alpha, range).unwrap().into()
        }
    };
    let split = centre + rng.uniform(-3.0, 3.0) * width;
    let floor = f64::EPSILON * farthest.max(split.abs()).max(1.0) / narrowest;
    (likelihood * prior, split, floor)
}

fn ln_add_exp(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        high
    } else {
        high + (low - high).exp().ln_1p()
    }
}

/// Splitting the range must reproduce the whole to this (on the log scale,
/// relative to |ln m| where that exceeds 1), plus ten times the
/// floating-point floor `random_model` reports.
const SPLIT_TOLERANCE: f64 = 1e-9;

#[test]
fn realistic_random_models_are_finite_and_split_consistently() {
    let mut rng = Rng(0x5eed_2026_1117);
    let mut failures = Vec::new();
    for i in 0..3000 {
        let (model, split, floor) = random_model(&mut rng, Ranges::Realistic);
        let pieces = (
            model.ln_integrate(None, None),
            model.ln_integrate(None, Some(split)),
            model.ln_integrate(Some(split), None),
        );
        let (whole, left, right) = match pieces {
            (Ok(w), Ok(l), Ok(r)) if w.is_finite() => (w, l, r),
            other => {
                failures.push(format!("#{i} {model:?} split at {split}: {other:?}"));
                continue;
            }
        };
        let combined = ln_add_exp(left, right);
        let error = (combined - whole).abs();
        // Written so that a NaN fails.
        let ok = error <= SPLIT_TOLERANCE * whole.abs().max(1.0) + 10.0 * floor;
        if !ok {
            failures.push(format!(
                "#{i} {model:?} split at {split}: whole {whole} vs pieces {combined} (error {error:.2e}, floor {floor:.1e})"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Far beyond realistic use, some models cannot be computed in double
/// precision at all, and an explicit integration error is the honest answer.
/// But nothing may panic, and no result may be NaN or a silent infinity (a
/// log marginal of -inf for a model whose true value is merely very negative,
/// e.g. -1e11, makes a Bayes factor of two such models NaN).
#[test]
fn extreme_random_models_never_return_nan_or_infinity() {
    let mut rng = Rng(0xe7_7e3e_2026_1117);
    let mut failures = Vec::new();
    for i in 0..3000 {
        let (model, split, _) = random_model(&mut rng, Ranges::Extreme);
        // Only the whole marginal: a piece entirely outside the prior's
        // support (a split below a uniform prior, say) is exactly 0, and its
        // log -inf is correct.
        let _ = split;
        if let Ok(v) = model.ln_integrate(None, None)
            && !v.is_finite()
        {
            failures.push(format!("#{i} {model:?}: {v}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

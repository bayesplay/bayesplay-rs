use crate::error::{Distribution, Error, Result, require_positive};
use crate::special::{LN_2PI, STIRLING_MIN, ln_one_minus_exp, stirling_remainder};

/// `ln B(a, b)`, the log of the beta function, accurate for large arguments
/// (see `ln_beta_accurate`).
pub fn lbeta(a: f64, b: f64) -> Result<f64> {
    require_positive(Distribution::Beta, "a", a)?;
    require_positive(Distribution::Beta, "b", b)?;
    Ok(ln_beta_accurate(a, b))
}

fn beta(shape1: f64, shape2: f64) -> Result<statrs::distribution::Beta> {
    require_positive(Distribution::Beta, "shape1", shape1)?;
    require_positive(Distribution::Beta, "shape2", shape2)?;
    statrs::distribution::Beta::new(shape1, shape2).map_err(|_| Error::InvalidParameter {
        distribution: Distribution::Beta,
        parameter: "shape1, shape2".into(),
        value: shape1,
        requirement: "rejected by statrs".into(),
    })
}

/// Beta distribution function. Accurate in both tails: probabilities below
/// `f64::MIN_POSITIVE` are still available on the log scale (`log_p`).
///
/// Computed by `ln_beta_tails` from `q` and `1 - q`, so neither tail loses
/// precision (statrs, used here before, returned `ln P(X > 1e-20) = 0` for
/// Beta(0.01, 2), where the truth is -1.01, and `-inf` for Beta(1e4, 1e4) at
/// 0.3).
pub fn pbeta(q: f64, shape1: f64, shape2: f64, lower_tail: bool, log_p: bool) -> Result<f64> {
    require_positive(Distribution::Beta, "shape1", shape1)?;
    require_positive(Distribution::Beta, "shape2", shape2)?;
    if q.is_nan() {
        return Ok(f64::NAN);
    }
    let (ln_lower, ln_upper) = ln_beta_tails(shape1, shape2, q, 1.0 - q);
    let ln_p = if lower_tail { ln_lower } else { ln_upper };
    Ok(if log_p { ln_p } else { ln_p.exp() })
}

/// `(ln I_x(a, b), ln(1 - I_x(a, b)))`, the log regularized incomplete beta
/// function and its complement, given `x` and `y = 1 - x` separately (so a
/// caller that knows `1 - x` more accurately than `x` does, e.g. the t
/// distribution, loses nothing).
///
/// The tail on the side of `x` where the continued fraction converges
/// quickly (`x < (a + 1) / (a + b + 2)`, or the mirror image) is computed on
/// the log scale; the other is `ln(1 - e^l)`. So both are accurate relative
/// to themselves, however small.
///
pub(crate) fn ln_beta_tails(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    if y <= 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    if x < (a + 1.0) / (a + b + 2.0) {
        let ln_lower =
            ln_beta_prefactor(a, b, x, y) - a.ln() + beta_continued_fraction(a, b, x).ln();
        (ln_lower, ln_one_minus_exp(ln_lower))
    } else {
        let ln_upper =
            ln_beta_prefactor(b, a, y, x) - b.ln() + beta_continued_fraction(b, a, y).ln();
        (ln_one_minus_exp(ln_upper), ln_upper)
    }
}

/// The continued fraction of DLMF 8.17.22,
///
///   I_x(a, b) = x^a y^b / (a B(a, b)) * 1 / (1 + d1 / (1 + d2 / (1 + ...))),
///   d(2m+1) = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)),
///   d(2m)   = m (b - m) x / ((a + 2m - 1)(a + 2m)),
///
/// by the modified Lentz algorithm. It converges quickly for
/// `x < (a + 1) / (a + b + 2)`, needing ~sqrt(max(a, b)) terms at worst.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const MAX_TERMS: usize = 100_000;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    // Lentz on 1 / (1 + d1 / (1 + d2 / ...)): f = 1 / D_1 * prod(C_j D_j).
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0));
    let mut f = d;
    for m in 1..MAX_TERMS {
        let m = m as f64;
        for numerator in [
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0)),
        ] {
            d = 1.0 / guard(1.0 + numerator * d);
            c = guard(1.0 + numerator / c);
            f *= c * d;
        }
        if (c * d - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    f
}

/// `ln(x^a y^b / B(a, b))`, with `y = 1 - x` given separately.
///
/// Its terms are each of size ~a ln a and can cancel almost completely (e.g.
/// Beta(1e4, 1e4) near its mean), so for large shapes it is rearranged around
/// the mean `x0 = a / (a + b)` with Stirling's series:
///
///   ln(x0^a y0^b / B(a, b))
///     = (ln a + ln b - ln(a + b)) / 2 - ln(2 pi) / 2 - R(a) - R(b) + R(a + b),
///   a ln(x / x0) = a ln1p((x b - y a) / a),   b ln(y / y0) = b ln1p((y a - x b) / b),
///
/// ([`ln_beta_accurate`]), and `ln x` near 1 as `ln1p(-y)`.
fn ln_beta_prefactor(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a.min(b) >= STIRLING_MIN {
        // ln(x / x0) and ln(y / y0): via ln1p near the mean, where the
        // ratios are near 1; directly further out, where (x b - y a) / a
        // would be -1 to within rounding (x tiny) and ln1p would lose it.
        let d = x * b - y * a;
        let ln_ratio = |r: f64, v: f64, share: f64| {
            if r.abs() < 0.5 {
                r.ln_1p()
            } else {
                v.ln() - share.ln()
            }
        };
        let around_mean =
            a * ln_ratio(d / a, x, a / (a + b)) + b * ln_ratio(-d / b, y, b / (a + b));
        let at_mean = 0.5 * (a.ln() + b.ln() - (a + b).ln())
            - 0.5 * LN_2PI
            - stirling_remainder(a)
            - stirling_remainder(b)
            + stirling_remainder(a + b);
        return around_mean + at_mean;
    }
    let ln_x = if x > 0.5 { (-y).ln_1p() } else { x.ln() };
    let ln_y = if y > 0.5 { (-x).ln_1p() } else { y.ln() };
    a * ln_x + b * ln_y - ln_beta_accurate(a, b)
}

/// `ln B(a, b)` without the cancellation of `ln Gamma(a) + ln Gamma(b) -
/// ln Gamma(a + b)` when a shape is large: with `a >= STIRLING_MIN` (and `b`
/// any size), from Stirling's series,
///
///   ln Gamma(a) - ln Gamma(a + b)
///     = -(a - 1/2) ln1p(b / a) - b ln(a + b) + b + R(a) - R(a + b).
pub(crate) fn ln_beta_accurate(a: f64, b: f64) -> f64 {
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    if big < STIRLING_MIN {
        return statrs::function::beta::ln_beta(a, b);
    }
    let ln_gamma_small = if small >= STIRLING_MIN {
        (small - 0.5) * small.ln() - small + 0.5 * LN_2PI + stirling_remainder(small)
    } else {
        statrs::function::gamma::ln_gamma(small)
    };
    ln_gamma_small - (big - 0.5) * (small / big).ln_1p() - small * (big + small).ln()
        + small
        + stirling_remainder(big)
        - stirling_remainder(big + small)
}

/// Beta density.
pub fn dbeta(x: f64, shape1: f64, shape2: f64, log: bool) -> Result<f64> {
    beta(shape1, shape2)?;
    let (a, b) = (shape1, shape2);
    let ln_density = if x.is_nan() {
        f64::NAN
    } else if !(0.0..=1.0).contains(&x) {
        f64::NEG_INFINITY
    } else if x == 0.0 || x == 1.0 {
        // At an endpoint the density is 0, finite or infinite depending on
        // whether the corresponding shape is above, at or below 1.
        let shape = if x == 0.0 { a } else { b };
        if shape < 1.0 {
            f64::INFINITY
        } else if shape > 1.0 {
            f64::NEG_INFINITY
        } else {
            -ln_beta_accurate(a, b)
        }
    } else {
        (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - ln_beta_accurate(a, b)
    };
    Ok(if log { ln_density } else { ln_density.exp() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_tails_match_r() {
        // R: pbeta(q, shape1, shape2, lower.tail, log.p = TRUE)
        for (q, a, b, lower_tail, want) in [
            (1e-70, 5.0, 1.0, true, -805.904_782_547_916),
            (1e-200, 3.0, 3.0, true, -1_379.248_470_703_433_4),
            (1e-20, 0.5, 0.5, true, -23.477_433_635_229_91),
            (0.3, 2.0, 5.0, true, -0.545_028_945_107_488_7),
            (1e-5, 200.0, 3.0, true, -2_292.666_687_469_742),
            (0.999_999, 2.0, 300.0, false, -4_138.946_058_112_584),
        ] {
            let got = pbeta(q, a, b, lower_tail, true).unwrap();
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "pbeta({q}, {a}, {b}, {lower_tail}): {got} vs {want}"
            );
        }
        assert_eq!(pbeta(1e-200, 3.0, 3.0, false, true).unwrap(), 0.0);
    }

    #[test]
    fn log_density_matches_r_near_the_endpoints() {
        // R: dbeta(x, shape1, shape2, log = TRUE)
        for (x, a, b, want) in [
            (5e-71, 5.0, 1.0, -645.886_976_848_138_4),
            (1e-300, 0.5, 0.5, 344.243_034_063_257_4),
            (1e-200, 2.0, 3.0, -458.032_111_949_021_2),
            (0.3, 2.0, 5.0, 0.770_524_801_581_289_8),
            (1.0 - 1e-12, 2.0, 0.5, 13.527_839_546_493_9),
        ] {
            let got = dbeta(x, a, b, true).unwrap();
            assert!(
                (got / want - 1.0).abs() < 1e-11,
                "dbeta({x}, {a}, {b}): {got} vs {want}"
            );
        }
        // R: dbeta(0, 1, 3) = 3, dbeta(0, 0.5, 3) = Inf, dbeta(0, 2, 3) = 0, dbeta(1, 2, 1) = 2
        assert!((dbeta(0.0, 1.0, 3.0, false).unwrap() / 3.0 - 1.0).abs() < 1e-12);
        assert_eq!(dbeta(0.0, 0.5, 3.0, false).unwrap(), f64::INFINITY);
        assert_eq!(dbeta(0.0, 2.0, 3.0, false).unwrap(), 0.0);
        assert!((dbeta(1.0, 2.0, 1.0, false).unwrap() / 2.0 - 1.0).abs() < 1e-12);
        assert_eq!(dbeta(1.5, 2.0, 1.0, false).unwrap(), 0.0);
    }

    #[test]
    fn linear_scale_and_endpoints() {
        assert_eq!(pbeta(0.0, 2.0, 3.0, true, false).unwrap(), 0.0);
        assert_eq!(pbeta(1.0, 2.0, 3.0, true, false).unwrap(), 1.0);
        assert_eq!(pbeta(-1.0, 2.0, 3.0, false, false).unwrap(), 1.0);
        // Beta(2, 1) has CDF x^2.
        for x in [1e-3, 0.25, 0.5, 0.9] {
            let lower = pbeta(x, 2.0, 1.0, true, false).unwrap();
            let upper = pbeta(x, 2.0, 1.0, false, false).unwrap();
            assert!((lower / (x * x) - 1.0).abs() < 1e-13);
            assert!((lower + upper - 1.0).abs() < 1e-14);
        }
    }
}

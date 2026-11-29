//! The log-scale distribution functions `pnorm`, `pt`, `pcauchy` and `pbeta`
//! checked in both tails against high-precision references, over grids that
//! reach probabilities far below `f64::MIN_POSITIVE` and include large shape
//! parameters. These are what truncated priors are normalised with.
//!
//! The references in `data/log_cdf.csv` were computed with mpmath, each in
//! two independent ways. See `validation/python/log_cdf_reference.py`.

const FIXTURE: &str = include_str!("data/log_cdf.csv");

/// Error in the log probability, relative to |ln p| where that exceeds 1.
/// Measured worst: normal and Cauchy 1e-15 or better; beta 1.1e-14
/// (Beta(1e4, 1e4) at 0.5); t 1.2e-12 (df = 1e6 at q = 3, where the
/// incomplete beta's continued fraction needs thousands of terms; TOMS 708
/// would use a separate asymptotic expansion there).
const LN_P_TOLERANCE: f64 = 1e-11;

struct Case {
    family: String,
    p1: f64,
    p2: f64,
    q: f64,
    ln_lower: f64,
    ln_upper: f64,
}

fn cases() -> Vec<Case> {
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("family,p1,p2,q,ln_lower,ln_upper")
    );
    lines
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let n = |i: usize| -> f64 {
                f[i].parse()
                    .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
            };
            Case {
                family: f[0].to_string(),
                p1: n(1),
                p2: n(2),
                q: n(3),
                ln_lower: n(4),
                ln_upper: n(5),
            }
        })
        .collect()
}

fn ln_p(c: &Case, lower_tail: bool) -> rmath::Result<f64> {
    match c.family.as_str() {
        "normal" => rmath::pnorm(c.q, c.p1, c.p2, lower_tail, true),
        "t" => rmath::pt(c.q, c.p1, lower_tail, true),
        "cauchy" => rmath::pcauchy(c.q, c.p1, c.p2, lower_tail, true),
        "beta" => rmath::pbeta(c.q, c.p1, c.p2, lower_tail, true),
        other => panic!("unknown family {other}"),
    }
}

#[test]
fn log_tails_match_reference() {
    let mut failures = Vec::new();
    for c in cases() {
        for (lower_tail, want) in [(true, c.ln_lower), (false, c.ln_upper)] {
            let got = ln_p(&c, lower_tail);
            let error = got.as_ref().map(|g| (g - want).abs()).unwrap_or(f64::NAN);
            // Written so that a NaN (or an error) fails.
            let ok = error <= LN_P_TOLERANCE * want.abs().max(1.0);
            if !ok {
                failures.push(format!(
                    "{}({}, {}) at q={} lower_tail={lower_tail}: {got:?} vs {want} (error {error:.2e})",
                    c.family, c.p1, c.p2, c.q
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

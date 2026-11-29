//! `dnt` and `pnt` checked against high-precision references over a grid of
//! `x`, `df` and `ncp` (8 x 11 x 13 points) that includes the far tails and
//! both sides of the seams where the implementations switch method.
//!
//! The references in `data/noncentral_t.csv` were computed with mpmath, each by
//! two independent methods that share nothing with the code under test, and
//! compared with Boost.Math. See `validation/python/noncentral_t_reference.py`.
//!
//! The tolerances are about 10x the worst error measured on this grid, so they
//! catch regressions without being sensitive to platform rounding.

const FIXTURE: &str = include_str!("data/noncentral_t.csv");

struct Case {
    x: f64,
    df: f64,
    ncp: f64,
    log_pdf: f64,
    log_cdf: f64,
    log_ccdf: f64,
}

impl Case {
    fn name(&self) -> String {
        format!("(x={}, df={}, ncp={})", self.x, self.df, self.ncp)
    }
}

fn cases() -> Vec<Case> {
    let mut lines = FIXTURE.lines();
    let header = lines.next().expect("fixture has a header");
    assert!(header.starts_with("x,df,ncp,log_pdf,log_cdf,log_ccdf"));
    lines
        .map(|line| {
            let f: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().unwrap_or_else(|_| panic!("bad number {v:?}")))
                .collect();
            Case {
                x: f[0],
                df: f[1],
                ncp: f[2],
                log_pdf: f[3],
                log_cdf: f[4],
                log_ccdf: f[5],
            }
        })
        .collect()
}

fn check(what: &str, failures: Vec<String>) {
    assert!(
        failures.is_empty(),
        "{} {what} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn fixture_covers_the_grid() {
    let cases = cases();
    assert_eq!(cases.len(), 8 * 11 * 13);
    for c in &cases {
        assert!(c.log_pdf.is_finite(), "{}", c.name());
        // The two tails sum to 1 (they are stored as logs).
        let total = c.log_cdf.exp() + c.log_ccdf.exp();
        assert!((total - 1.0).abs() < 1e-15, "{}: {total}", c.name());
    }
}

/// Error in the log density, i.e. relative error in the density. Measured
/// worst: 9.1e-13.
const LOG_DENSITY_TOLERANCE: f64 = 1e-11;

#[test]
fn log_density_matches_reference() {
    let failures = cases()
        .iter()
        .filter_map(|c| {
            let got = rmath::dnt(c.x, c.df, c.ncp, true).unwrap();
            let error = (got - c.log_pdf).abs();
            // Written so that a NaN fails.
            let ok = error <= LOG_DENSITY_TOLERANCE;
            (!ok).then(|| {
                format!(
                    "dnt{}: {got} vs {} (error {error:.2e})",
                    c.name(),
                    c.log_pdf
                )
            })
        })
        .collect();
    check("log density", failures);
}

#[test]
fn density_matches_reference_or_underflows() {
    let failures = cases()
        .iter()
        .filter_map(|c| {
            let got = rmath::dnt(c.x, c.df, c.ncp, false).unwrap();
            let want = c.log_pdf.exp();
            let ok = if want < f64::MIN_POSITIVE {
                got < f64::MIN_POSITIVE
            } else {
                (got / want).ln().abs() <= LOG_DENSITY_TOLERANCE
            };
            (!ok).then(|| format!("dnt{}: {got:e} vs {want:e}", c.name()))
        })
        .collect();
    check("density", failures);
}

/// Absolute error of either tail. Lenth's series stops at an error bound of
/// 1e-12, so this is the accuracy it promises. Measured worst: 9.6e-13.
const TAIL_TOLERANCE: f64 = 2e-12;

/// Error in the log of either tail, which `pnt` keeps accurate relative to
/// the tail however small it is (small tails are integrated). Measured worst:
/// 3.3e-12. (Before small tails were integrated, Lenth's series gave 1e-8
/// relative at e^-14 and -inf at e^-53.)
const LOG_TAIL_TOLERANCE: f64 = 3e-11;

#[test]
fn tails_match_reference() {
    let mut failures = Vec::new();
    for c in cases() {
        for (lower_tail, log_want) in [(true, c.log_cdf), (false, c.log_ccdf)] {
            let got = rmath::pnt(c.x, c.df, c.ncp, lower_tail, false).unwrap();
            let want = log_want.exp();
            // Written so that a NaN fails.
            let close = (got - want).abs() <= TAIL_TOLERANCE;
            if !close || !(0.0..=1.0).contains(&got) {
                failures.push(format!(
                    "pnt{} lower_tail={lower_tail}: {got:e} vs {want:e}",
                    c.name()
                ));
            }
        }
    }
    check("tail", failures);
}

#[test]
fn log_tails_match_reference_everywhere() {
    let mut failures = Vec::new();
    for c in cases().iter() {
        for (lower_tail, log_want) in [(true, c.log_cdf), (false, c.log_ccdf)] {
            let got = rmath::pnt(c.x, c.df, c.ncp, lower_tail, true).unwrap();
            // Relative to |ln P|, since the grid has tails down to ~e^-5500,
            // far below f64's range on the linear scale. A NaN fails.
            let error = (got - log_want).abs();
            let ok = error <= LOG_TAIL_TOLERANCE * log_want.abs().max(1.0);
            if !ok {
                failures.push(format!(
                    "ln pnt{} lower_tail={lower_tail}: {got} vs {log_want} (error {error:.2e})",
                    c.name()
                ));
            }
        }
    }
    check("log tail", failures);
}

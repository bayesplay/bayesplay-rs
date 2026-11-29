//! rmath's simpler distribution functions (log densities of the normal, t,
//! Cauchy, beta, exponential, uniform, binomial and chi-squared; log
//! distribution functions of the exponential, uniform and binomial) checked
//! against closed forms evaluated by mpmath at 50 digits, including deep
//! tails and large parameters. See `validation/python/densities_reference.py`.

const FIXTURE: &str = include_str!("data/densities.csv");

/// Error in the log value, relative to |ln v| where that exceeds 1. Measured
/// worst: 1.5e-13 (dt at df = 30) and 1.3e-13 (dbeta at Beta(1e4, 1e4)).
/// Before the fixes: dt was off by up to 5e19 (df = 1e9) and -inf at
/// x = 1e200, pexp's log upper tail -inf, punif's upper tail 1e-5, dbinom
/// 1.3e-10 (n = 1e5) and dchisq 9e-13 (df = 1e4).
const LN_TOLERANCE: f64 = 1e-12;

fn evaluate(function: &str, a: [f64; 4]) -> rmath::Result<f64> {
    match function {
        "dnorm" => rmath::dnorm(a[0], a[1], a[2], true),
        "dt" => rmath::dt(a[0], a[1], true),
        "dcauchy" => rmath::dcauchy(a[0], a[1], a[2], true),
        "dbeta" => rmath::dbeta(a[0], a[1], a[2], true),
        "dexp" => rmath::dexp(a[0], a[1], true),
        "pexp_lower" => rmath::pexp(a[0], a[1], true, true),
        "pexp_upper" => rmath::pexp(a[0], a[1], false, true),
        "dunif" => rmath::dunif(a[0], a[1], a[2], true),
        "punif_lower" => rmath::punif(a[0], a[1], a[2], true, true),
        "punif_upper" => rmath::punif(a[0], a[1], a[2], false, true),
        "dbinom" => rmath::dbinom(a[0], a[1], a[2], true),
        "pbinom_lower" => rmath::pbinom(a[0], a[1], a[2], true, true),
        "pbinom_upper" => rmath::pbinom(a[0], a[1], a[2], false, true),
        "dchisq" => rmath::dchisq(a[0], a[1], true),
        other => panic!("unknown function {other}"),
    }
}

#[test]
fn simple_distribution_functions_match_reference() {
    let mut failures = Vec::new();
    let mut lines = FIXTURE.lines();
    assert!(
        lines
            .next()
            .expect("header")
            .starts_with("function,a1,a2,a3,a4,ln_value")
    );
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let n = |i: usize| -> f64 {
            f[i].parse()
                .unwrap_or_else(|_| panic!("bad number {:?}", f[i]))
        };
        let (args, want) = ([n(1), n(2), n(3), n(4)], n(5));
        let got = evaluate(f[0], args);
        let error = got.as_ref().map(|g| (g - want).abs()).unwrap_or(f64::NAN);
        // Written so that a NaN (or an error) fails.
        // Equal infinities (e.g. ln 0 = -inf at a support boundary) match.
        let ok =
            got.as_ref().is_ok_and(|g| *g == want) || error <= LN_TOLERANCE * want.abs().max(1.0);
        if !ok {
            failures.push(format!(
                "{}{:?}: {got:?} vs {want} (error {error:.2e})",
                f[0],
                &args[..3]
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

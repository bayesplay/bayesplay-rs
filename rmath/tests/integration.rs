use std::cell::Cell;
use std::convert::Infallible;

use rmath::IntegrationError;
use rmath::integration::{LogIntegrationError, ln_integrate_kernel, truncated_ln_normalization};

#[test]
fn log_integral_preserves_an_underflowing_gaussian_mass() {
    let centre = 42.0;
    let width = 0.01;
    let log_mass = ln_integrate_kernel(
        |x| Ok::<_, Infallible>(-1000.0 - 0.5 * ((x - centre) / width).powi(2)),
        f64::NEG_INFINITY,
        f64::INFINITY,
        [(centre, width)],
        [],
    )
    .unwrap();
    let expected = -1000.0 + width.ln() + 0.5 * std::f64::consts::TAU.ln();
    assert!((log_mass - expected).abs() < 1e-10);
    assert_eq!(log_mass.exp(), 0.0);
}

#[test]
fn log_integral_preserves_the_first_callback_error_during_quadrature() {
    let failures = Cell::new(0);
    let result = ln_integrate_kernel(
        |x| {
            // The mode and curvature probes are near 0.5, inside this region.
            if (0.4..0.6).contains(&x) {
                Ok(0.0)
            } else {
                let index = failures.get() + 1;
                failures.set(index);
                Err(index)
            }
        },
        0.0,
        1.0,
        [],
        [],
    );
    assert!(matches!(result, Err(LogIntegrationError::Evaluation(1))));
}

#[test]
fn log_integral_reports_nan_bounds_before_evaluating_the_kernel() {
    let result = ln_integrate_kernel(
        |_| -> Result<f64, Infallible> { panic!("unexpected kernel evaluation") },
        f64::NAN,
        1.0,
        [],
        [],
    );
    assert!(matches!(
        result,
        Err(LogIntegrationError::Integration(
            IntegrationError::NanBounds
        ))
    ));
}

#[test]
fn narrow_interval_mass_matches_its_uniform_width() {
    let lower = 0.4;
    let upper = lower + 1e-12;
    let mass = truncated_ln_normalization(
        lower,
        upper,
        |x, lower_tail| rmath::punif(x, 0.0, 1.0, lower_tail, true),
        |x| rmath::dunif(x, 0.0, 1.0, true),
    )
    .unwrap();
    assert!((mass - (upper - lower).ln()).abs() < 1e-12);
}

#[test]
fn intervals_outside_the_support_have_zero_mass() {
    for (lower, upper) in [(-2.0, -1.0), (2.0, 3.0)] {
        let mass = truncated_ln_normalization(
            lower,
            upper,
            |x, lower_tail| rmath::punif(x, 0.0, 1.0, lower_tail, true),
            |x| rmath::dunif(x, 0.0, 1.0, true),
        )
        .unwrap();
        assert_eq!(mass, f64::NEG_INFINITY);
    }
}

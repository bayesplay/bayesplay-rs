use super::{IntegrationError, Quadrature, ToleranceMode};

/// A failure while evaluating or integrating a log kernel.
#[derive(Debug, thiserror::Error)]
pub enum LogIntegrationError<E> {
    /// The log-density callback returned an error.
    #[error("log kernel evaluation failed: {0}")]
    Evaluation(#[source] E),
    /// The numerical integration failed.
    #[error(transparent)]
    Integration(#[from] IntegrationError),
}

/// Number of peak widths either side of a peak that are integrated as a finite
/// window. Nothing is truncated (the tails are integrated separately); this
/// only decides where the quadrature concentrates its effort.
const PEAK_WINDOW_WIDTHS: f64 = 8.0;

/// Maximum iterations of golden-section search used to locate the kernel's
/// mode; each shrinks the bracket by a factor of 0.618.
const MODE_SEARCH_ITERATIONS: usize = 100;

/// A semi-infinite piece is integrated over `ln|x|` when its finite end is
/// more than this many kernel scales from zero.
const LOG_TRANSFORM_SCALES: f64 = 1e3;

/// Cut points closer together than this many (narrowest) peak widths are
/// merged.
const MERGE_CUTS_WIDTHS: f64 = 0.5;

/// The mode search stops once its bracket is this many (narrowest) peak
/// widths wide.
const MODE_TOLERANCE_WIDTHS: f64 = 0.05;

/// When a piece cannot meet its tolerance, its estimate is still used if its
/// estimated relative error is below this times |ln m| (so the log marginal
/// is accurate to about this relative to itself) ...
const BEST_EFFORT_LOG_ACCURACY: f64 = 1e-9;

/// ... and below this in any case.
const BEST_EFFORT_MAX_ERROR: f64 = 0.1;

/// A boundary mode whose decay width is below this many double spacings is
/// integrated analytically (`f(b) w`), since quadrature cannot sample it.
const UNRESOLVABLE_SPACINGS: f64 = 64.0;

/// An existing window covers the mode's own only if it is at most this many
/// times wider.
const MODE_WINDOW_COVERED: f64 = 4.0;

/// A core piece longer than this many (narrowest) peak widths, other than
/// the mode's, is integrated outward in growing steps like a tail.
const CORE_STEP_WIDTHS: f64 = 64.0;

/// The first tail piece beyond a window spans this many (narrowest) peak
/// widths; each further piece is twice as wide as the last.
const TAIL_FIRST_STEP_WIDTHS: f64 = 8.0;

/// A tail is integrated piece by piece until the kernel has fallen by
/// `e^-TAIL_DROP` from its peak and the last piece held less than
/// `e^-TAIL_DROP` of the core's mass.
const TAIL_DROP: f64 = 40.0;

/// At most this many stepped pieces per tail (the widths double, so 64
/// pieces reach 2^64 widths); the rest is then integrated in one piece.
const TAIL_MAX_STEPS: usize = 64;

/// Returns the natural log of the integral of `exp(ln_f)` over
/// `[lower, upper]`, either of which may be infinite.
///
/// Supply `(centre, width)` windows around known peaks and any additional
/// landmarks to guide the mode search. Empty iterators are valid. The
/// integrator estimates the mode, rescales the density near its maximum,
/// and integrates the windows and tails separately to retain accuracy for
/// narrow peaks and integrals too small to represent on the ordinary scale.
///
/// An empty interval (`lower >= upper`) has log integral `-inf`. NaN bounds
/// return [`IntegrationError::NanBounds`]. The first error from `ln_f` is
/// returned as [`LogIntegrationError::Evaluation`].
pub fn ln_integrate_kernel<E>(
    ln_f: impl Fn(f64) -> Result<f64, E>,
    lower: f64,
    upper: f64,
    windows: impl IntoIterator<Item = (f64, f64)>,
    landmarks: impl IntoIterator<Item = f64>,
) -> Result<f64, LogIntegrationError<E>> {
    if lower.is_nan() || upper.is_nan() {
        return Err(IntegrationError::NanBounds.into());
    }
    if lower >= upper {
        return Ok(f64::NEG_INFINITY);
    }
    let mut windows: Vec<(f64, f64)> = windows
        .into_iter()
        .filter(|(centre, width)| centre.is_finite() && width.is_finite() && *width > 0.0)
        .map(|(centre, width)| (centre.clamp(lower, upper), width))
        .collect();

    // --- Find the scale M (the kernel's maximum) and the mode's window ---
    let eval = |x: f64| {
        let value = ln_f(x).map_err(LogIntegrationError::Evaluation)?;
        Ok(if value.is_nan() {
            f64::NEG_INFINITY
        } else {
            value
        })
    };
    let mut points: Vec<f64> = windows
        .iter()
        .map(|&(centre, _)| centre)
        .chain(landmarks.into_iter().filter(|x| x.is_finite()))
        .map(|x| x.clamp(lower, upper))
        .filter(|x| x.is_finite())
        .collect();
    if points.is_empty() {
        let fallback = match (lower.is_finite(), upper.is_finite()) {
            (true, true) => 0.5 * (lower + upper),
            _ => 0.0_f64.clamp(lower, upper),
        };
        points.push(fallback);
    }
    let mut best = (points[0], eval(points[0])?);
    for &x in &points[1..] {
        let value = eval(x)?;
        if value > best.1 {
            best = (x, value);
        }
    }
    let (a, b) = points
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    let min_width = windows
        .iter()
        .map(|&(_, width)| width)
        .fold(f64::INFINITY, f64::min);
    if a < b {
        // Locating the mode to a small fraction of the narrowest peak is
        // plenty: it shifts the log scale by < 1e-3 and the window negligibly.
        let tolerance = if min_width.is_finite() {
            MODE_TOLERANCE_WIDTHS * min_width
        } else {
            0.0
        };
        let mode = golden_section_max(&eval, a, b, tolerance)?;
        if mode.1 > best.1 {
            best = mode;
        }
    }
    let (mode, peak) = best;
    let mode_width = curvature_width(&eval, mode, min_width, lower, upper)?;

    if let Some(width) = mode_width
        && (mode == lower || mode == upper)
        && peak.is_finite()
        && width < UNRESOLVABLE_SPACINGS * f64::EPSILON * mode.abs().max(f64::MIN_POSITIVE)
    {
        return Ok(peak + width.ln());
    }
    if let Some(width) = mode_width
        && !windows.iter().any(|&(centre, w)| {
            (centre - mode).abs() < w.min(width) && w <= MODE_WINDOW_COVERED * width
        })
    {
        windows.push((mode, width));
    }
    let scale = if peak.is_finite() { peak } else { 0.0 };

    // --- Split into windows (core) and tails ---
    let mut cuts: Vec<f64> = windows
        .iter()
        .flat_map(|&(centre, width)| {
            let half = PEAK_WINDOW_WIDTHS * width;
            [centre - half, centre, centre + half]
        })
        .map(|x| x.clamp(lower, upper))
        .collect();
    cuts.sort_by(f64::total_cmp);
    // Overlapping windows leave near-duplicate cuts; each sliver between them
    // would cost a full quadrature rule, so merge cuts closer than this.
    let min_gap = MERGE_CUTS_WIDTHS
        * windows
            .iter()
            .map(|&(_, w)| w)
            .fold(f64::INFINITY, f64::min);
    cuts.dedup_by(|later, kept| *later - *kept < min_gap);
    let (core_lower, core_upper) = match (cuts.first(), cuts.last()) {
        (Some(&first), Some(&last)) if first < last => (first, last),
        _ => (lower, upper),
    };
    cuts.retain(|x| *x > core_lower && *x < core_upper);
    let core_pieces = std::iter::once(core_lower)
        .chain(cuts)
        .chain(std::iter::once(core_upper))
        .collect::<Vec<_>>();

    let defaults = Quadrature::default();
    // The scale the kernel varies on: its narrowest peak, or 1 without hints.
    let unit = windows
        .iter()
        .map(|&(_, width)| width)
        .fold(f64::INFINITY, f64::min);
    let unit = if unit.is_finite() { unit } else { 1.0 };
    let mut error = None;
    // Integrates one piece and returns the log of its integral. `ln_abs_tol`
    // is an absolute tolerance on the log scale (None: the default).
    let mut ln_integrate_piece =
        |a: f64, b: f64, ln_abs_tol: Option<f64>, tolerance: ToleranceMode| {
            // A semi-infinite piece far from zero is integrated over
            // u = ln|x|: its mass may sit at the scale of its finite end (e.g.
            // a beta-prime prior on [1e200, inf)), far beyond where the
            // quadrature's map of an infinite interval samples, while in u a
            // polynomial tail decays on a unit scale. Nearer zero the plain
            // map is accurate, and cheaper for kernels that are expensive to
            // evaluate at huge |x|.
            let far = |end: f64| end.abs() > LOG_TRANSFORM_SCALES * unit;
            let (sign, lower, upper) = if b == f64::INFINITY && a > 0.0 && far(a) {
                (1.0, a.ln(), f64::INFINITY)
            } else if a == f64::NEG_INFINITY && b < 0.0 && far(b) {
                (-1.0, (-b).ln(), f64::INFINITY)
            } else {
                (0.0, a, b)
            };
            // The transformed integrand carries a Jacobian |x|, so scale it by
            // the largest |x| at which the kernel is near its peak.
            let piece_scale = if sign == 0.0 {
                scale
            } else {
                let mode_in_piece = mode > a && mode < b;
                scale
                    + lower.max(if mode_in_piece {
                        mode.abs().ln()
                    } else {
                        lower
                    })
            };
            let abs_tol = ln_abs_tol.map_or_else(
                || {
                    let length = upper - lower;
                    if length.is_finite() {
                        defaults.abs_tol * length.max(1.0)
                    } else {
                        defaults.abs_tol
                    }
                },
                |l| (l - piece_scale).exp(),
            );
            let attempt = Quadrature {
                lower,
                upper,
                abs_tol,
                tolerance,
                ..Default::default()
            }
            .integrate_best_effort(|t: f64| {
                // dx = |x| du when x = sign * e^u.
                let (x, ln_jacobian) = if sign == 0.0 {
                    (t, 0.0)
                } else {
                    (sign * t.exp(), t)
                };
                if x.is_infinite() {
                    // e^u overflowed: a density has no mass at infinity.
                    return 0.0;
                }
                match ln_f(x) {
                    Ok(value) => (value + ln_jacobian - piece_scale).exp(),
                    Err(e) => {
                        error.get_or_insert(e);
                        f64::NAN
                    }
                }
            });
            if let Some(e) = error.take() {
                return Err(LogIntegrationError::Evaluation(e));
            }
            let (result, failure) = attempt?;
            if let Some(failure) = failure {
                let relative = result.delta / result.value;
                let acceptable = (BEST_EFFORT_LOG_ACCURACY * piece_scale.abs().max(1.0))
                    .min(BEST_EFFORT_MAX_ERROR);
                if !(result.value > 0.0 && result.value.is_finite() && relative <= acceptable) {
                    return Err(LogIntegrationError::Integration(failure));
                }
            }
            Ok(piece_scale + result.value.ln())
        };

    let pieces: Vec<(f64, f64)> = core_pieces.windows(2).map(|w| (w[0], w[1])).collect();
    let first = pieces
        .iter()
        .position(|&(a, b)| a <= mode && mode <= b)
        .unwrap_or(0);
    let mut ln_core = f64::NEG_INFINITY;
    for (i, &(a, b)) in std::iter::once(&pieces[first])
        .chain(pieces[..first].iter())
        .chain(pieces[first + 1..].iter())
        .enumerate()
    {
        let ln_piece = if i == 0 || !ln_core.is_finite() {
            ln_integrate_piece(a, b, None, ToleranceMode::Both)?
        } else {
            let ln_tol = Some(defaults.rel_tol.ln() + ln_core);
            if b - a > CORE_STEP_WIDTHS * unit {
                let (edge, end) = if b <= mode { (b, a) } else { (a, b) };
                step_outward(
                    &mut ln_integrate_piece,
                    &eval,
                    (edge, end),
                    unit,
                    (ln_tol, ToleranceMode::Either),
                    (ln_core, scale),
                )?
            } else {
                ln_integrate_piece(a, b, ln_tol, ToleranceMode::Either)?
            }
        };
        ln_core = ln_add_exp(ln_core, ln_piece);
    }

    // The tails hold little mass, so they only need to be accurate relative to
    // the core. Demanding relative accuracy on their own tiny values is slow
    // (densities there can be expensive) and can fail to converge at all.
    let (ln_tail_tol, tail_mode) = if ln_core.is_finite() {
        (Some(defaults.rel_tol.ln() + ln_core), ToleranceMode::Either)
    } else {
        (None, ToleranceMode::Both)
    };
    let mut ln_total = ln_core;
    for (edge, end) in [(core_lower, lower), (core_upper, upper)] {
        let ln_tail = step_outward(
            &mut ln_integrate_piece,
            &eval,
            (edge, end),
            unit,
            (ln_tail_tol, tail_mode),
            (ln_core, scale),
        )?;
        ln_total = ln_add_exp(ln_total, ln_tail);
    }
    Ok(ln_total)
}

fn step_outward<E>(
    piece: &mut impl FnMut(f64, f64, Option<f64>, ToleranceMode) -> Result<f64, E>,
    eval: &impl Fn(f64) -> Result<f64, E>,
    (edge, end): (f64, f64),
    unit: f64,
    (ln_abs_tol, tolerance): (Option<f64>, ToleranceMode),
    (ln_reference, scale): (f64, f64),
) -> Result<f64, E> {
    let direction = if end >= edge { 1.0 } else { -1.0 };
    let ordered = |x: f64, y: f64| if direction > 0.0 { (x, y) } else { (y, x) };
    // False once `near` reaches `end`, including when both are infinite
    // (inf - inf is NaN).
    let remaining = |near: f64| (end - near) * direction > 0.0;
    let mut total = f64::NEG_INFINITY;
    let mut near = edge;
    let mut step = TAIL_FIRST_STEP_WIDTHS * unit;
    for _ in 0..TAIL_MAX_STEPS {
        if !remaining(near) {
            break;
        }
        let far = near + direction * step;
        if !far.is_finite() || (far - end) * direction >= 0.0 {
            let (a, b) = ordered(near, end);
            total = ln_add_exp(total, piece(a, b, ln_abs_tol, tolerance)?);
            near = end;
            break;
        }
        let (a, b) = ordered(near, far);
        let ln_piece = piece(a, b, ln_abs_tol, tolerance)?;
        total = ln_add_exp(total, ln_piece);
        near = far;
        step *= 2.0;
        // Written so that a NaN counts as negligible.
        let significant = ln_piece > ln_reference - TAIL_DROP;
        if !significant && eval(far)? < scale - TAIL_DROP {
            break;
        }
    }
    // The rest, beyond where the kernel has died away (or after
    // TAIL_MAX_STEPS pieces).
    if remaining(near) {
        let (a, b) = ordered(near, end);
        total = ln_add_exp(total, piece(a, b, ln_abs_tol, tolerance)?);
    }
    Ok(total)
}

/// `ln(exp(a) + exp(b))` without overflow; `-inf` acts as zero.
/// R's Mathlib has the same formula as `logspace_add()` in `nmath/pgamma.c`.
fn ln_add_exp(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        high
    } else {
        high + (low - high).exp().ln_1p()
    }
}

/// Maximizes `f` over `[a, b]` by golden-section search until the bracket is
/// narrower than `tolerance`, returning `(argmax, max)`. Exact for unimodal `f`
/// (e.g. a log-concave kernel); for other kernels it finds a local maximum,
/// which is all the scaling needs.
fn golden_section_max<E>(
    f: &impl Fn(f64) -> Result<f64, E>,
    mut a: f64,
    mut b: f64,
    tolerance: f64,
) -> Result<(f64, f64), E> {
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let (mut fc, mut fd) = (f(c)?, f(d)?);
    for _ in 0..MODE_SEARCH_ITERATIONS {
        if (b - a).abs() <= tolerance.max(f64::EPSILON * (a.abs() + b.abs())) {
            break;
        }
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = f(d)?;
        }
    }
    Ok(if fc >= fd { (c, fc) } else { (d, fd) })
}

/// Estimates the width of the kernel's peak at `mode` from the curvature of
/// its log, `1 / sqrt(-(ln f)'')`. Returns `None` where that is not defined
/// (e.g. the mode is on a boundary of `[lower, upper]` or the log is not
/// locally concave).
fn curvature_width<E>(
    f: &impl Fn(f64) -> Result<f64, E>,
    mode: f64,
    scale_hint: f64,
    lower: f64,
    upper: f64,
) -> Result<Option<f64>, E> {
    let h = if scale_hint.is_finite() {
        1e-3 * scale_hint
    } else {
        1e-3 * mode.abs().max(1.0)
    };
    let h = if (upper - lower).is_finite() {
        h.min(1e-3 * (upper - lower))
    } else {
        h
    };
    let (inside_left, inside_right) = (mode - h > lower, mode + h < upper);
    let centre = f(mode)?;
    if inside_left && inside_right {
        let mut step = h;
        while mode - step > lower && mode + step < upper && step.is_finite() {
            let (left, right) = (f(mode - step)?, f(mode + step)?);
            let curvature = (left - 2.0 * centre + right) / (step * step);
            if curvature.is_finite() && curvature < 0.0 {
                let width = (-curvature).sqrt().recip();
                let noise = 4.0 * f64::EPSILON * centre.abs().max(1.0) / (step * step);
                if step <= 1e-2 * width && noise <= 1e-3 * -curvature {
                    return Ok(Some(width));
                }
                if step > 1e-2 * width {
                    // The step is already coarse relative to the peak; the
                    // estimate is the best available.
                    return Ok(Some(width));
                }
            }
            step *= 10.0;
        }
        return Ok(None);
    }
    // On (or within h of) a boundary: decay rate into the interior.
    let side = if inside_right {
        1.0
    } else if inside_left {
        -1.0
    } else {
        return Ok(None);
    };
    let decay = (centre - f(mode + side * h)?) / h;
    Ok((decay.is_finite() && decay > 0.0).then(|| decay.recip()))
}

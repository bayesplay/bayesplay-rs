//! Paired decision audit. Run the release example with --audit-lookup.
use super::*;

fn audit(name: &str, study: PlannedStudy) {
    let cached = Schedule::prepare(&study, true);
    let direct = Schedule::prepare(&study, false);
    let mut mismatches = 0;
    let mut first = None;
    for seed in 0..20_000 {
        let reference = simulate(&direct, seed, None);
        let lookup = simulate(&cached, seed, None);
        if reference != lookup {
            mismatches += 1;
            first.get_or_insert((seed, reference, lookup));
        }
    }
    let mut near = (0, 0);
    let mut interior = (0, 0);
    let mut resolved = 0;
    for look in &cached.looks {
        let Some(region) = &look.region else { continue };
        resolved += 1;
        let differs = |x| {
            let bf = look.alt.log_predictive_ratio(&look.nul, x).unwrap();
            assert!(!bf.is_nan(), "{name}: undefined score at {x}");
            region.at(x) != Support::of_log(bf, cached.log_cutoff)
        };
        for &edge in region.boundaries() {
            for x in [edge.next_down(), edge, edge.next_up()] {
                near.0 += usize::from(differs(x));
                near.1 += 1;
            }
        }
        let (lo, hi) = region.searched_window();
        for i in 0..2048 {
            let x = lo + (hi - lo) * (i as f64 + 0.5) / 2048.0;
            interior.0 += usize::from(differs(x));
            interior.1 += 1;
        }
    }
    println!(
        "{name}: {resolved}/4 resolved, {mismatches}/20000 stopping mismatches, first {first:?}; grid {interior:?}, boundary {near:?} (mismatches, probes)"
    );
}

pub(super) fn run_audit() {
    let point = |x| PointPrior::new(x).unwrap().into();
    let uniform = |lo, hi| UniformPrior::new(lo, hi).unwrap().into();
    let normal = LOOKS.map(|n| {
        NormalLikelihood::new(0.0, (n as f64).sqrt().recip())
            .unwrap()
            .into()
    });
    let base = PlannedStudy {
        likelihoods: normal.to_vec(),
        alt: point(0.5),
        nul: point(0.0),
        effect: 0.25,
        cutoff: 3.0,
    };
    audit("normal point", base.clone());
    audit(
        "reversed near tie",
        PlannedStudy {
            alt: base.nul,
            nul: base.alt,
            cutoff: 1.000001,
            ..base.clone()
        },
    );
    audit(
        "disjoint tails",
        PlannedStudy {
            alt: NormalPrior::new(-0.37, 0.35, (None, None)).unwrap().into(),
            nul: point(-0.37),
            effect: -0.37,
            ..base.clone()
        },
    );
    let alt = uniform(-0.1, 0.7);
    let nul = uniform(-15.0, 16.0);
    // Both intervals contain the generating effect. At the last look the local
    // maximum is near the midpoint of the narrower interval. Put the threshold
    // just below it to exercise a short H1 interval inside a wide search window.
    let peak = (normal[3] * alt)
        .predictive()
        .log_predictive_ratio(&(normal[3] * nul).predictive(), 0.3)
        .unwrap();
    let narrow = PlannedStudy {
        alt,
        nul,
        effect: 0.3,
        cutoff: peak.exp() * 0.99999,
        ..base.clone()
    };
    let last = &Schedule::prepare(&narrow, true).looks[3];
    let se = (LOOKS[3] as f64).sqrt().recip();
    for x in [0.3, 0.4] {
        let marginal = |a: f64, b: f64| {
            let cdf = |z| rmath::pnorm(z, x, se, true, false).unwrap();
            (cdf(b) - cdf(a)) / (b - a)
        };
        let bf = marginal(-0.1, 0.7) / marginal(-15.0, 16.0);
        let direct = last.alt.log_predictive_ratio(&last.nul, x).unwrap();
        assert!((bf.ln() - direct).abs() < 1e-9);
        println!(
            "last look x={x}, BF={bf:.8}, cutoff={:.8}, analytic {:?}, lookup {:?}",
            narrow.cutoff,
            Support::of(bf, narrow.cutoff),
            last.region.as_ref().unwrap().at(x)
        );
    }
    audit("narrow interval", narrow);
    audit(
        "one-group d",
        PlannedStudy {
            likelihoods: LOOKS
                .map(|n| NoncentralDLikelihood::new(0.0, n as f64).unwrap().into())
                .to_vec(),
            ..base.clone()
        },
    );
    audit(
        "unbalanced d",
        PlannedStudy {
            likelihoods: LOOKS
                .map(|n| {
                    NoncentralD2Likelihood::new(0.0, n as f64, (n / 2 + 1) as f64)
                        .unwrap()
                        .into()
                })
                .to_vec(),
            alt: point(-0.6),
            effect: -0.2,
            cutoff: 10.0,
            ..base
        },
    );
}

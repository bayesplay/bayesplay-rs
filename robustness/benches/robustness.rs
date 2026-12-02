//! Compare uncached scalar integration with cached sweeps and grids.
//!
//! Run with `cargo bench -p robustness`.

use std::hint::black_box;

use bayesplay::prelude::*;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main};
use robustness::{Comparison, ParamRange, PriorParam, grid, sweep};

/// A likelihood with a Cauchy and a normal alternative, each with the two
/// parameters to vary: where the prior is, then how wide it is.
struct Case {
    name: &'static str,
    likelihood: Likelihood,
    alternatives: [(&'static str, Prior, ParamRange, ParamRange); 2],
}

fn range(param: PriorParam, lower: f64, upper: f64) -> ParamRange {
    ParamRange::new(param, lower, upper, 0)
}

fn cases() -> [Case; 3] {
    use PriorParam::*;
    let effect_sizes = [
        (
            "cauchy",
            CauchyPrior::new(0.0, 0.707, (None, None)).unwrap().into(),
            range(Location, -0.707, 0.707),
            range(Scale, 0.3535, 1.414),
        ),
        (
            "normal",
            NormalPrior::new(0.0, 0.5, (None, None)).unwrap().into(),
            range(Mean, -0.5, 0.5),
            range(Sd, 0.25, 1.0),
        ),
    ];
    let raw_units = [
        (
            "cauchy",
            CauchyPrior::new(0.0, 10.0, (None, None)).unwrap().into(),
            range(Location, -10.0, 10.0),
            range(Scale, 5.0, 20.0),
        ),
        (
            "normal",
            NormalPrior::new(0.0, 15.0, (None, None)).unwrap().into(),
            range(Mean, -15.0, 15.0),
            range(Sd, 7.5, 30.0),
        ),
    ];
    [
        Case {
            name: "normal",
            likelihood: NormalLikelihood::new(5.0, 3.0).unwrap().into(),
            alternatives: raw_units,
        },
        Case {
            name: "noncentral_d",
            likelihood: NoncentralDLikelihood::new(0.48, 40.0).unwrap().into(),
            alternatives: effect_sizes,
        },
        Case {
            name: "student_t",
            likelihood: StudentTLikelihood::new(5.0, 11.0, 12.0).unwrap().into(),
            alternatives: raw_units,
        },
    ]
}

fn scalar_batch(comparison: &Comparison, alternatives: &[Prior]) -> Vec<f64> {
    let null = (comparison.likelihood * comparison.null)
        .integral()
        .unwrap();
    alternatives
        .iter()
        .map(|&prior| (comparison.likelihood * prior).integral().unwrap() / null)
        .collect()
}

fn benchmark_baselines(
    group: &mut BenchmarkGroup<'_, WallTime>,
    comparison: &Comparison,
    priors: &[Prior],
) {
    group.bench_function(BenchmarkId::new("scalar", priors.len()), |b| {
        b.iter(|| scalar_batch(black_box(comparison), black_box(priors)))
    });
    let alternatives: Vec<_> = priors.iter().copied().map(Some).collect();
    group.bench_function(BenchmarkId::new("core batch", priors.len()), |b| {
        b.iter(|| {
            bayesfactors(
                comparison.likelihood,
                black_box(&alternatives),
                comparison.null,
            )
            .unwrap()
        })
    });
}

fn benchmarks(c: &mut Criterion) {
    #[cfg(feature = "parallel")]
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    #[cfg(feature = "parallel")]
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for case in cases() {
        for (prior, alternative, place, width) in case.alternatives {
            let comparison = Comparison {
                likelihood: case.likelihood,
                alternative,
                null: PointPrior::new(0.0).unwrap().into(),
            };
            let name = format!("{} x {prior}", case.name);
            for steps in [100, 512] {
                let vary = ParamRange { steps, ..width };
                let result = sweep(&comparison, &vary).unwrap();
                let priors = result
                    .values()
                    .iter()
                    .map(|&width| vary.param.set(&alternative, width).unwrap())
                    .collect::<Vec<_>>();
                let mut group = c.benchmark_group(format!("{name} sweep"));
                benchmark_baselines(&mut group, &comparison, &priors);
                group.bench_function(BenchmarkId::new("cached serial", priors.len()), |b| {
                    let evaluate = || sweep(black_box(&comparison), black_box(&vary)).unwrap();
                    #[cfg(feature = "parallel")]
                    b.iter(|| serial.install(evaluate));
                    #[cfg(not(feature = "parallel"))]
                    b.iter(evaluate);
                });
                #[cfg(feature = "parallel")]
                group.bench_function(BenchmarkId::new("cached 4 workers", priors.len()), |b| {
                    b.iter(|| {
                        parallel
                            .install(|| sweep(black_box(&comparison), black_box(&vary)).unwrap())
                    })
                });
                group.finish();
            }

            for steps in [32, 64, 99] {
                let x = ParamRange { steps, ..place };
                let y = ParamRange { steps, ..width };
                let priors = y
                    .values()
                    .into_iter()
                    .flat_map(|width| {
                        let row = y.param.set(&alternative, width).unwrap();
                        x.values()
                            .into_iter()
                            .map(move |place| x.param.set(&row, place).unwrap())
                    })
                    .collect::<Vec<_>>();
                let mut group = c.benchmark_group(format!("{name} grid"));
                benchmark_baselines(&mut group, &comparison, &priors);
                group.bench_function(BenchmarkId::new("cached serial", priors.len()), |b| {
                    let evaluate =
                        || grid(black_box(&comparison), black_box(&x), black_box(&y)).unwrap();
                    #[cfg(feature = "parallel")]
                    b.iter(|| serial.install(evaluate));
                    #[cfg(not(feature = "parallel"))]
                    b.iter(evaluate);
                });
                #[cfg(feature = "parallel")]
                group.bench_function(BenchmarkId::new("cached 4 workers", priors.len()), |b| {
                    b.iter(|| {
                        parallel.install(|| {
                            grid(black_box(&comparison), black_box(&x), black_box(&y)).unwrap()
                        })
                    })
                });
                group.finish();
            }
        }
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = benchmarks
}
criterion_main!(benches);

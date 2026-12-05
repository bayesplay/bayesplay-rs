//! Run with cargo run --release -p planning --example sequential_benchmark.
#[path = "sequential_benchmark/lookup_audit.rs"]
mod lookup_audit;

use rayon::prelude::*;
use std::time::Instant;

use bayesplay::prelude::*;
use planning::{
    Conclusions, PlannedStudy, Rng, RunningStats, Support, conclusions, one_sample_d, two_sample_d,
};

fn grow(group: &mut RunningStats, n: usize, effect: f64, rng: &mut Rng) {
    for _ in group.count()..n {
        group.push(effect + rng.normal());
    }
}

const LOOKS: [usize; 4] = [10, 20, 40, 80];

#[derive(Default, PartialEq, Debug)]
struct Outcome {
    decisions: Vec<(usize, Support)>,
    paths: Vec<Vec<f64>>,
}

struct Look {
    design: Likelihood,
    alt: Predictive,
    nul: Predictive,
    region: Option<Conclusions>,
}

// Cache only immutable design quantities. Every repetition still draws a new cohort.
struct Schedule {
    looks: Vec<Look>,
    log_cutoff: f64,
    effect: f64,
}

impl Schedule {
    fn prepare(study: &PlannedStudy, cache_regions: bool) -> Self {
        let prepare_look = |&design: &Likelihood| {
            let region = if cache_regions {
                let single = PlannedStudy {
                    likelihoods: vec![design],
                    alt: study.alt,
                    nul: study.nul,
                    effect: study.effect,
                    cutoff: study.cutoff,
                };
                conclusions(&single).unwrap().pop().unwrap()
            } else {
                None
            };
            Look {
                design,
                alt: (design * study.alt).predictive(),
                nul: (design * study.nul).predictive(),
                region,
            }
        };
        let looks = if cache_regions {
            study.likelihoods.par_iter().map(prepare_look).collect()
        } else {
            study.likelihoods.iter().map(prepare_look).collect()
        };
        Self {
            looks,
            log_cutoff: study.cutoff.ln(),
            effect: study.effect,
        }
    }
}

fn simulate(schedule: &Schedule, seed: u64, mut path: Option<&mut Vec<f64>>) -> (usize, Support) {
    let mut rng = Rng::new(seed);
    let (mut a, mut b) = (RunningStats::default(), RunningStats::default());
    for (look, &n) in LOOKS.iter().enumerate() {
        grow(&mut a, n, schedule.effect, &mut rng);
        let model = &schedule.looks[look];
        let x = match model.design {
            Likelihood::Normal(_) => a.mean(),
            Likelihood::NoncentralD(_) => one_sample_d(&a),
            Likelihood::NoncentralD2(design) => {
                let n2 = design.n2 as usize;
                grow(&mut b, n2, 0.0, &mut rng);
                two_sample_d(&a, &b)
            }
            _ => unreachable!(),
        };
        let region = model.region.as_ref().filter(|region| {
            let (lo, hi) = region.searched_window();
            lo <= x && x <= hi
        });
        let score = (path.is_some() || region.is_none())
            .then(|| model.alt.log_predictive_ratio(&model.nul, x).unwrap());
        if let Some(path) = path.as_deref_mut() {
            path.push(score.unwrap().exp());
        }
        let decision = region.map_or_else(
            || Support::of_log(score.unwrap(), schedule.log_cutoff),
            |r| r.at(x),
        );
        if decision != Support::Inconclusive || look + 1 == LOOKS.len() {
            return (look, decision);
        }
    }
    unreachable!("the final scheduled look always terminates")
}

fn run(schedule: &Schedule, studies: usize, seed: u64, parallel: bool) -> Outcome {
    let retained = studies.min(30);
    let mut paths = vec![Vec::new(); retained];
    let mut decisions = vec![(0, Support::Inconclusive); studies];
    let seed_for = |index: usize| seed.wrapping_add(index as u64);
    if parallel {
        let (tracked, remaining) = decisions.split_at_mut(retained);
        rayon::join(
            || {
                tracked
                    .par_iter_mut()
                    .zip(&mut paths)
                    .enumerate()
                    .for_each(|(i, (out, path))| {
                        *out = simulate(schedule, seed_for(i), Some(path));
                    })
            },
            || {
                remaining.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = simulate(schedule, seed_for(retained + i), None);
                })
            },
        );
    } else {
        for (i, out) in decisions.iter_mut().enumerate() {
            *out = simulate(schedule, seed_for(i), paths.get_mut(i));
        }
    }
    Outcome { decisions, paths }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--audit-lookup") {
        lookup_audit::run_audit();
        return;
    }
    println!(
        "{} workers; median ms: direct serial, direct parallel, regions parallel (setup included), cached serial, cached parallel",
        rayon::current_num_threads()
    );
    let null: Prior = PointPrior::new(0.0).unwrap().into();
    let point: Prior = PointPrior::new(0.5).unwrap().into();
    let interval: Prior = UniformPrior::new(0.0, 1.0).unwrap().into();
    for (name, alt) in [
        ("normal point", point),
        ("normal uniform", interval),
        ("one-group d", point),
        ("two-group d", point),
    ] {
        let likelihoods = LOOKS
            .map(|n| {
                let n = n as f64;
                match name {
                    "one-group d" => NoncentralDLikelihood::new(0.0, n).unwrap().into(),
                    "two-group d" => NoncentralD2Likelihood::new(0.0, n, n).unwrap().into(),
                    _ => NormalLikelihood::new(0.0, n.sqrt().recip()).unwrap().into(),
                }
            })
            .to_vec();
        let study = PlannedStudy {
            likelihoods,
            alt,
            nul: null,
            effect: 0.25,
            cutoff: 3.0,
        };
        for studies in [100, 5_000, 50_000] {
            let cached = Schedule::prepare(&study, true);
            let mut times = [const { Vec::new() }; 5];
            for repeat in 0..5 {
                let seed = 1234 + repeat as u64 * 100_000;
                let mut outcomes = Vec::new();
                for k in 0..times.len() {
                    let method = (k + repeat) % times.len();
                    let start = Instant::now();
                    let result = match method {
                        0 | 1 => run(
                            &Schedule::prepare(&study, false),
                            studies,
                            seed,
                            method == 1,
                        ),
                        2 => run(&Schedule::prepare(&study, true), studies, seed, true),
                        3 | 4 => run(&cached, studies, seed, method == 4),
                        _ => unreachable!(),
                    };
                    times[method].push(start.elapsed().as_secs_f64() * 1000.0);
                    outcomes.push(result);
                }
                assert!(
                    outcomes.windows(2).all(|w| w[0] == w[1]),
                    "{name}, {studies}, seed {seed}"
                );
            }
            let medians = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[2]
            });
            println!("{name}, {studies}: {medians:.3?} ms");
        }
    }
}

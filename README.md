# bayesplay-rs

A Rust library for computing Bayes factor for simple one-parameter models, based on the `bayesplay` package in R. 

Bayes factors can be computed by specifying a likelihood, and a prior for each hypothesis. These can then be combined in mathematically sensible ways (multiplication, integration, and division) to compute a Bayes factor, and posterior and predictive distributions. 

It is a Rust implementation of the approach taken by the [bayesplay](https://bayesplay.github.io/bayesplay/) R package, and its results are tested against that package, against [BayesFactor](https://cran.r-project.org/package=BayesFactor) and against high-precision reference values.

## Crates

| Crate                    | What it is                                                                                                       |
|--------------------------|------------------------------------------------------------------------------------------------------------------|
| [`bayesplay`](bayesplay) | The library: likelihoods, priors, models, posteriors and Bayes factors.                                          |
| [`rmath`](rmath)         | R-style distribution functions (`dnorm`, `pnorm`, `dt`, `pnt`, ...) and numerical integration                    |
| [`interface`](interface) | JSON (serde) definitions of likelihoods and priors, for calling the library from other languages or a front end. |

The [`robustness` crate](robustness) computes one-parameter sweeps, rectangular grids, and contiguous evidence regions.

## Robustness requests

Use [`interface::robustness`](interface/src/robustness_api.rs) with a likelihood, alternative prior, null prior, one or two `vary` entries, and an optional `cutoff`. Each variation names an alternative-prior parameter and supplies `lower`, `upper`, and optionally `steps`. A sweep defaults to 100 steps and includes the original parameter value. A grid defaults to 32 steps per axis, with cell `(i, j)` at `j * x.len() + i`. A failed cell has JSON `null` for both BF10 and support. Sweep region endpoints are the first and last tested coordinates in each run.

Run `cargo bench -p robustness` to compare scalar integration, the core batch evaluator, and the serial robustness request, or `cargo bench -p robustness --features parallel` to include four-worker runs. The scalar baseline evaluates each alternative independently and reuses the null marginal. Benchmark names report the number of alternatives actually evaluated, including inserted originals.

Before the batch evaluators were consolidated, a native Criterion `--quick 'noncentral_d x cauchy'` run on arm64 macOS with Rust 1.99.1 produced these indicative timings.

| Workload | Scalar | Cached serial | Cached, four workers |
|---|---:|---:|---:|
| 102-value sweep | 128 ms | 2.44 ms | 2.50 ms |
| 514-value sweep | 646 ms | 6.77 ms | 6.75 ms |
| 1,089-cell grid | 1.44 s | 16.6 ms | 15.7 ms |
| 4,225-cell grid | 5.31 s | 54.4 ms | 40.8 ms |

## Using it

Add the library as a git dependency:

```toml
[dependencies]
bayesplay = { git = "https://github.com/bayesplay/bayesplay-rs" }
```

Building needs Rust 1.88 or later (the crates use the 2024 edition).

### A Bayes factor

```rust
use bayesplay::prelude::*;

// The data: an observed mean of 0.5 with a standard error of 0.2.
let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();

// H1: the effect is somewhere around zero.
let h1_prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
let h1_model: Model = likelihood * h1_prior;

// H0: the effect is exactly zero.
let h0_prior: Prior = PointPrior::new(0.0).unwrap().into();
let h0_model: Model = likelihood * h0_prior;

// The Bayes factor is the ratio of the two marginal likelihoods.
let bf10 = (h1_model.integral().unwrap()) / (h0_model.integral().unwrap());
```

### A posterior

```rust
use bayesplay::prelude::*;

let likelihood: Likelihood = NormalLikelihood::new(0.5, 0.2).unwrap().into();
let prior: Prior = NormalPrior::new(0.0, 1.0, (None, None)).unwrap().into();
let posterior = (likelihood * prior).posterior().unwrap();

let density = posterior.function(0.4).unwrap();
let probability = posterior.integrate(Some(0.0), Some(1.0)).unwrap();
```

### Truncated priors

Priors take an optional `(lower, upper)` range, for one-sided or interval
hypotheses:

```rust
use bayesplay::prelude::*;

// A half-normal prior.
let positive = NormalPrior::new(0.0, 1.0, (Some(0.0), None)).unwrap();

// A Cauchy prior restricted to [-2, 2].
let bounded = CauchyPrior::new(0.0, 0.707, (Some(-2.0), Some(2.0))).unwrap();
```



## Likelihoods and priors

| Likelihood | For |
| --- | --- |
| `NormalLikelihood` | A mean with a known standard error |
| `StudentTLikelihood` | A mean with a scaled and shifted *t* distribution (`mean`, `sd`, `df`) |
| `NoncentralTLikelihood` | A *t* statistic |
| `NoncentralDLikelihood` | A one-sample (or paired) Cohen's *d* |
| `NoncentralD2Likelihood` | An independent-samples Cohen's *d* |
| `BinomialLikelihood` | Successes out of a number of trials |
| `VarianceRatioLikelihood` | A variance relative to a reference variance |

| Prior | Notes |
| --- | --- |
| `NormalPrior` | Can be truncated |
| `CauchyPrior` | Can be truncated |
| `StudentTPrior` | Can be truncated |
| `UniformPrior` | |
| `BetaPrior` | For a probability; can be truncated |
| `BetaPrimePrior` | Symmetric, for a positive ratio; can be truncated |
| `PointPrior` | A point mass, for point null hypotheses |

All the constructors validate the parameters and return an error for invalid parameters.

## JSON interface

The `interface` crate describes likelihoods and priors as JSON, with each parameter given by name. `ll` and `ul` are the optional lower and upper limits of a prior.

```rust
use bayesplay::prelude::*;
use interface::{LikelihoodInterface, PriorInterface};

let likelihood: LikelihoodInterface = serde_json::from_str(
    r#"{"family": "variance_ratio",
        "params": [{"name": "u", "value": 1.6}, {"name": "df", "value": 9}]}"#,
)
.unwrap();

let prior: PriorInterface = serde_json::from_str(
    r#"{"family": "beta_prime",
        "params": [{"name": "alpha", "value": 0.5}, {"name": "ll", "value": 1}]}"#,
)
.unwrap();

let model = Likelihood::try_from(likelihood).unwrap() * Prior::try_from(prior).unwrap();

let marginal = model.integral().unwrap();
```

## Development

```sh
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

### Validation fixtures

Run this from the repository root to build the Docker image and regenerate all eleven reference CSVs.

```sh
make fixtures
```

The first build downloads the dependencies and compiles the Boost.Math helper. Subsequent runs reuse the image layers.
The container writes to `bayesplay/tests/data` and `rmath/tests/data` as your user. You can also select a single fixture by path.

```sh
make rmath/tests/data/densities.csv
```

The generators live in [validation/python](validation/python) and [validation/r](validation/r), with the Boost.Math helper in [validation/cpp](validation/cpp).
Fixture generation requires only Make and Docker on the host. For Python development, `make typecheck` runs strict Pyright locally using uv and the locked project.

The reference values for the *t*-test Bayes factors in
`bayesplay/tests/data/bayesfactor_ttest.csv` are generated by `validation/r/bayesfactor_ttest.R` using the BayesFactor package.

The noncentral *t* density and distribution function in `rmath` are checked against `rmath/tests/data/noncentral_t.csv`: high-precision values from [mpmath](https://mpmath.org/), each computed by two independent methods and compared with [Boost.Math](https://github.com/boostorg/math). See [noncentral_t_reference.py](validation/python/noncentral_t_reference.py) for the methods.

The marginal likelihoods (`Model::ln_integrate`) are checked against `bayesplay/tests/data/marginals.csv`: 211 likelihood x prior pairs covering every family, truncated priors and extreme models, each computed with mpmath by two methods (a direct integral, and a closed form or an independent integral representation where one exists), and compared with the R bayesplay package.

The integrator is also checked on 400 seeded random models
(`bayesplay/tests/data/random_models.csv`, from `random_models_reference.py`), and for robustness on thousands more without references: every marginal must be finite, and splitting the range must reproduce the whole.

The log-scale distribution functions (`pnorm`, `pt`, `pcauchy`, `pbeta`) and the normalising constants of truncated priors are checked the same way, against `rmath/tests/data/log_cdf.csv` and `bayesplay/tests/data/truncated_priors.csv`. The variance-ratio model is checked against the bfvartest package and mpmath (`validation/r/bfvartest_onesd.R` and `validation/python/bfvartest_mpmath.py`).

## Third-party code and acknowledgements

- **R.** Parts of the noncentral *t* functions in `rmath/src/distributions/t.rs` are translated from R's Mathlib (`src/nmath/pnt.c`, `dnt.c` and `dpq.h`), Copyright (C) 1998-2021 The R Core Team and Copyright (C) 2003-2015 The R Foundation, licensed under the GNU General Public License, version 2 or later: `pnt`'s series, which is based on Algorithm AS 243 (Lenth, 1989, *Applied Statistics*, 38, 185-189), and `dnt`'s argument handling, value at 0 and fallback. The file's header lists exactly what was translated.
- **[Boost.Math](https://github.com/boostorg/math)** (Boost Software License 1.0). The integration `dnt` and `pnt` use where R's methods lose accuracy adapts the approach of Boost's `non_central_t_left_tail_integral()`, including its rearrangement of the chi density around 1. No Boost code is translated or included. Boost is also a second reference in the tests. - **[libm](https://github.com/rust-lang/libm)** (MIT OR Apache-2.0) provides `erfc` for `pnorm`. It is a port of FreeBSD's msun (Copyright (C) 1993 Sun Microsystems).
- **[statrs](https://github.com/statrs-dev/statrs)** (MIT) provides `ln Gamma` for small arguments, the normal, exponential and uniform densities, and parameter validation. The other distribution functions are computed in `rmath`, because statrs' versions were inaccurate in the tails or at large parameters (found by the reference tests).
- **[gkquad](https://github.com/Kogia-sima/gkquad-rs)** (MIT) provides the adaptive Gauss-Kronrod quadrature, an implementation of QUADPACK's QAGS and QAGP routines. ## Licence

Copyright (C) 2025-2026 Lincoln Colling

This program is free software; you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation; either version 2 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

The full text of the licence is in [LICENSE](LICENSE).

# Move numerical integration into `rmath`

## 1. Extract the log-kernel integrator

- Move `ln_integrate_kernel` from `bayesplay/src/compute/model.rs` to `rmath/src/integration/log_kernel.rs`. Expose it through `rmath::integration` alongside the existing `Quadrature` API.
- Have it accept a fallible log-density callback, resolved bounds, peak windows expressed as centre and width, and optional landmarks. Return the log integral directly so callers can represent mass below the floating-point range.
- Move mode search, curvature estimation, window placement, tail stepping, changes of variable, log-space summation, and best-effort tolerances together. Carry over the current constants and order of operations.
- Distinguish a callback error carrying the caller’s original error from a numerical failure carrying `rmath::IntegrationError`. Preserve the first callback error even if quadrature also reports a failure.

## 2. Extract truncated interval mass

- Move `truncated_ln_normalization` from `bayesplay/src/common/mod.rs` into `rmath::integration`. It takes a log CDF and log density and can be tested with an ordinary distribution.
- Move the narrow-interval threshold and midpoint-scaled quadrature with it. Reuse `rmath::special::ln_one_minus_exp` for the CDF difference. Preserve the CDF fallback when quadrature fails and propagate errors from the distribution callbacks.
- Route the normal, Cauchy, Student t, beta, and beta-prime priors through this helper. Each prior still supplies its own distribution, support, and interpretation of a zero normalizing mass.

## 3. Wire Bayesian operations to the numerical API

- Keep `Prior::ln_integrate` and `Model::ln_integrate` as the domain entry points. They validate inputs, intersect requested bounds with prior support, and handle a point prior by evaluating whether the interval includes the point. A singleton can carry point mass even though its continuous area is zero.
- For continuous mass, build the normalized prior kernel once per call, combine it with the log likelihood for a model, and pass the family-specific peak hints to `rmath`. Map callback and quadrature failures back to the existing `IntegralError` variants.
- Keep the shared requested-bounds logic beside the domain integration interface in `bayesplay`, so `Prior` can use it without reaching into the model implementation. Preserve the distinction between invalid user bounds and a valid request outside the support.
- Keep the public `Integrate` trait and `Auc` in the `bayesplay` prelude. They express operations on priors, models, and posteriors, including division of marginal likelihoods in log space. Posterior normalization and predictive Jacobians also belong here.

## 4. Verify the extraction

- Exercise the new `rmath` API directly with an analytically integrable log density whose ordinary integral underflows, a narrow interval with known mass, and a callback that fails during quadrature.
- Run the existing `bayesplay` tests for bounded point masses, sharp likelihoods, extreme Bayes factors, truncated priors, posterior normalization, and predictives. Use the current reference values and tolerances. Run the `interface` tests against the same public API.
- Check that production `bayesplay` code contains no direct `Quadrature` or `ToleranceMode` use and that `rmath` builds independently. Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace --locked`. The pre-refactor test baseline is 345 passing tests and doctests.

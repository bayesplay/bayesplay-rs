# Reference rates for the planning crate, following BFDA 0.5.1.
#
# BFDA is not on CRAN. This script uses BFDA's own bf10_t() from
# package/R/0-ttestFunctions.R and the sampling and analysis rules from
# package/R/t.paired.R, t.between.R, 1-Simulation.R and 2-Analysis.R
# (github.com/nicebread/BFDA, commit 1fd2bf7a, version 0.5.1).
#
# Regenerate from the repository root with:
#   make planning/tests/data/bfda_planning.csv
# or directly:
#   cd planning/tests/data && Rscript ../../../validation/r/bfda_planning.R
#
# Fixed-n rows are analytic. BF10(t) is solved for the cutoff and its
# reciprocal, then the noncentral-t sampling distribution gives the probability
# of each decision. No Monte Carlo error enters those rows.
#
# Sequential rows reimplement BFDA.sim()/BFDA.analyze(): draw the maximum
# sample once, test accumulating prefixes, and stop at the first look whose
# BF10 crosses either boundary. Studies that reach n.max without crossing are
# counted as inconclusive; BFDA.analyze reports them separately as
# "terminating at n.max". `average_size` and the quantiles are for one group,
# matching BFDA's endpoint$n. `average_size` is left unrounded so the Rust test
# can compare it to planning's unrounded ASN directly.

suppressMessages(library(hypergeo))

# --- BFDA 0.5.1, package/R/0-ttestFunctions.R -------------------------------
A <- function(t, n, nu, mu.delta, g) {
  Re(hypergeo::genhypergeo(
    U = (nu + 1) / 2, L = 1 / 2,
    z = mu.delta^2 * t^2 / (2 * (1 / n + g) * ((1 + n * g) * nu + t^2))
  ))
}
beta_term <- function(t, n, nu, mu.delta, g) {
  mu.delta * t / sqrt(1 / 2 * (1 / n + g) * ((1 + n * g) * nu + t^2)) *
    exp(lgamma((nu + 2) / 2) - lgamma((nu + 1) / 2)) *
    Re(hypergeo::genhypergeo(
      U = (nu + 2) / 2, L = 3 / 2,
      z = mu.delta^2 * t^2 / (2 * (1 / n + g) * ((1 + n * g) * nu + t^2))
    ))
}
term_normalprior <- function(t, n, nu, mu.delta, g) {
  (1 + n * g)^(-1 / 2) * exp(-mu.delta^2 / (2 * (1 / n + g))) *
    (1 + t^2 / (nu * (1 + n * g)))^(-(nu + 1) / 2) *
    (A(t, n, nu, mu.delta, g) + beta_term(t, n, nu, mu.delta, g))
}
integrand <- function(g, t, n, nu, mu.delta, r, kappa) {
  tmp <- term_normalprior(t, n, nu, mu.delta, g)
  pg_log <- kappa / 2 * (2 * log(r) + log(kappa / 2)) - lgamma(kappa / 2) -
    (kappa / 2 + 1) * log(g) - r^2 * kappa / (2 * g)
  tmp * exp(pg_log)
}
bf10_t <- function(t, n1, n2 = NULL, independentSamples = FALSE,
                   prior.location, prior.scale, prior.df,
                   rel.tol = .Machine$double.eps^0.25) {
  neff <- ifelse(independentSamples, n1 * n2 / (n1 + n2), n1)
  nu <- ifelse(independentSamples, n1 + n2 - 2, n1 - 1)
  numerator <- integrate(integrand, lower = 0, upper = Inf,
    t = t, n = neff, nu = nu, mu.delta = prior.location,
    r = prior.scale, kappa = prior.df, rel.tol = rel.tol
  )$value
  numerator / (1 + t^2 / nu)^(-(nu + 1) / 2)
}

RSCALE <- sqrt(2) / 2

# BFDA's default integration tolerance is machine-eps^(1/4), roughly 1e-4.
# A tight tolerance removes integration noise from the reference rates.
bf <- function(t, n1, n2 = NULL) {
  bf10_t(t, n1 = n1, n2 = n2, independentSamples = !is.null(n2),
    prior.location = 0, prior.scale = RSCALE, prior.df = 1, rel.tol = 1e-12)
}

# Cross-check the transcribed BFDA function against BayesFactor's independent
# implementation. BayesFactor is already used elsewhere in the validation
# fixtures; the same JZS t-test model is implemented in both.
for (case in list(c(3, 50, 0), c(-3, 50, 0), c(2.5, 20, 20), c(4, 10, 15))) {
  t <- case[1]
  n1 <- case[2]
  n2 <- case[3]
  reference <- if (n2 > 0) bf(t, n1, n2) else bf(t, n1)
  bfbf <- BayesFactor::ttest.tstat(
    t, n1 = n1, n2 = n2, rscale = RSCALE, simple = TRUE
  )
  scale <- max(1, abs(bfbf))
  if (abs(reference - bfbf) > 1e-8 * scale) {
    stop(sprintf(
      "bf10_t and BayesFactor disagree at t=%g n1=%g n2=%g: %.12g vs %.12g",
      t, n1, n2, reference, bfbf
    ))
  }
}

# --- Decision regions at a fixed design -------------------------------------
design_grid <- function(n1, n2) {
  grid <- seq(0, 20, length.out = 801)
  list(
    n1 = n1, n2 = n2, grid = grid,
    values = vapply(grid, function(t) bf(t, n1, n2), numeric(1)),
    neff = if (is.null(n2)) n1 else n1 * n2 / (n1 + n2),
    nu = if (is.null(n2)) n1 - 1 else n1 + n2 - 2
  )
}

# Last t whose BF10 is below `target`. BF10 is symmetric in t and eventually
# increases, so this is the outer edge of the central H0 region.
grid_root <- function(d, target) {
  below <- which(d$values < target)
  if (!length(below)) return(NA_real_)
  i <- max(below)
  if (i >= length(d$grid)) return(NA_real_)
  uniroot(function(t) bf(t, d$n1, d$n2) - target,
    c(d$grid[i], d$grid[i + 1]), tol = 1e-12
  )$root
}

fixed_rates <- function(d, effect, cutoff) {
  lower <- grid_root(d, 1 / cutoff)
  upper <- grid_root(d, cutoff)
  ncp <- effect * sqrt(d$neff)
  # A missing lower root means BF10 never falls to 1/cutoff; the H0 region is
  # empty. A missing upper root means BF10 never reaches the H1 cutoff.
  h0 <- if (is.na(lower)) 0 else
    pt(lower, d$nu, ncp) - pt(-lower, d$nu, ncp)
  h1 <- if (is.na(upper)) 0 else
    pt(-upper, d$nu, ncp) + pt(upper, d$nu, ncp, lower.tail = FALSE)
  c(h0, 1 - h0 - h1, h1)
}

# --- Sequential simulation --------------------------------------------------
simulate_study <- function(type, effect, ns, cutoff) {
  max_n <- max(ns)
  stop_n <- numeric(0)
  decision <- character(0)
  for (b in seq_len(B_sims)) {
    if (type == "paired") {
      x <- rnorm(max_n, effect, 1)
      for (n in ns) {
        value <- bf(t.test(x[1:n], mu = 0)$statistic, n)
        if (value >= cutoff || value <= 1 / cutoff) break
      }
    } else {
      x <- rnorm(max_n, 0, 1)
      y <- rnorm(max_n, 0, 1) - effect
      for (n in ns) {
        value <- bf(t.test(x[1:n], y[1:n], var.equal = TRUE)$statistic, n, n)
        if (value >= cutoff || value <= 1 / cutoff) break
      }
    }
    stop_n[b] <- n
    decision[b] <- if (value >= cutoff) "H1" else
      if (value <= 1 / cutoff) "H0" else "inc"
  }
  c(
    h0 = mean(decision == "H0"),
    inconclusive = mean(decision == "inc"),
    h1 = mean(decision == "H1"),
    average_size = mean(stop_n),
    asn_se = sd(stop_n) / sqrt(B_sims),
    p50 = ceiling(unname(quantile(stop_n, .5))),
    p80 = ceiling(unname(quantile(stop_n, .8))),
    p90 = ceiling(unname(quantile(stop_n, .9))),
    p95 = ceiling(unname(quantile(stop_n, .95)))
  )
}

set.seed(20261209)
B_sims <- 10000

rows <- list()
row <- function(...) {
  rows[[length(rows) + 1]] <<- data.frame(..., stringsAsFactors = FALSE)
}

for (type in c("paired", "between")) {
  sizes <- if (type == "paired") c(10, 20, 50, 100) else c(5, 10, 25, 50)
  for (n in sizes) {
    d <- design_grid(n, if (type == "between") n else NULL)
    for (effect in c(0, 0.2, 0.3, 0.5, 0.8)) {
      for (cutoff in c(1.5, 3, 6, 10)) {
        r <- fixed_rates(d, effect, cutoff)
        row(
          kind = "fixed", type = type, effect = effect,
          n1 = n, n2 = if (type == "between") n else NA,
          n_min = NA, n_max = NA, step = NA,
          cutoff = cutoff, studies = NA, h0 = r[1], inconclusive = r[2],
          h1 = r[3], average_size = NA, asn_se = NA,
          p50 = NA, p80 = NA, p90 = NA, p95 = NA
        )
      }
    }
  }
}

sequential <- list(
  list(type = "paired", effect = 0.4, n_min = 50, n_max = 300, step = 5, cutoff = 6),
  list(type = "paired", effect = 0.3, n_min = 20, n_max = 100, step = 10, cutoff = 3),
  list(type = "paired", effect = 0.5, n_min = 20, n_max = 150, step = 10, cutoff = 6),
  list(type = "between", effect = 0.5, n_min = 20, n_max = 100, step = 10, cutoff = 3),
  list(type = "between", effect = 0.5, n_min = 20, n_max = 100, step = 10, cutoff = 6),
  list(type = "between", effect = 0.3, n_min = 20, n_max = 100, step = 10, cutoff = 3)
)
for (s in sequential) {
  ns <- seq(s$n_min, s$n_max, by = s$step)
  if (tail(ns, 1) != s$n_max) {
    stop("the last sequential look must equal n_max")
  }
  r <- simulate_study(s$type, s$effect, ns, s$cutoff)
  row(
    kind = "sequential", type = s$type, effect = s$effect,
    n1 = NA, n2 = NA, n_min = s$n_min, n_max = s$n_max, step = s$step,
    cutoff = s$cutoff, studies = B_sims, h0 = r["h0"],
    inconclusive = r["inconclusive"], h1 = r["h1"],
    average_size = r["average_size"], asn_se = r["asn_se"],
    p50 = r["p50"], p80 = r["p80"], p90 = r["p90"], p95 = r["p95"]
  )
}

out <- do.call(rbind, rows)
write.csv(out, "bfda_planning.csv", row.names = FALSE, na = "", quote = FALSE)
cat("wrote", nrow(out), "rows to bfda_planning.csv\n")

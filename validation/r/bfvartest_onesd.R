# Reference one-sample variance Bayes factors from the bfvartest package
# (Dablander, van den Bergh, Wagenmakers & Ly, arXiv:2003.06278), for
# bayesplay/tests/bfvartest_reference.rs.
#
# bfvartest itself needs rstan to install, but its one-sample test only uses
# base R, so this sources the two files it needs from a checkout of
# https://github.com/fdabl/bfvartest (GPL >= 3; not included here):
#
#   make bayesplay/tests/data/bfvartest_onesd_reference.csv
#
# Parameter mapping. bfvartest works in the precision tau = 1 / sigma^2 with
# the prior tau / tau0 ~ BetaPrime(u, u), and gives intervals for
# phi = popsd / sigma. bayesplay works in the variance ratio
# r = sigma^2 / popsd^2 = 1 / phi^2, with VarianceRatioLikelihood(u_obs, df)
# where u_obs = s^2 / popsd^2 and df = n - 1, and BetaPrimePrior(alpha) on r.
# A symmetric beta prime is invariant under taking reciprocals, so alpha = u,
# a phi-interval [lo, hi] is the r-interval [1 / hi^2, 1 / lo^2], and the
# point null phi = 1 is r = 1.
#
# bfvartest integrates with R's integrate(), so its values are good to about
# 1e-6 relative at best.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript bfvartest_onesd.R /path/to/bfvartest")
source(file.path(args[1], "R", "helpers.R"))
source(file.path(args[1], "R", "main.R"))

grid <- expand.grid(
  n = c(5, 10, 30, 100, 1000),
  ratio = c(0.3, 0.8, 1.0, 1.6, 4.0),
  u = c(0.5, 2.16, 4.5),
  hypotheses = c("point", "greater", "less", "band", "interval_null")
)

intervals <- list(
  point = list(alt = c(0, Inf), null = NULL),
  greater = list(alt = c(1, Inf), null = NULL),
  less = list(alt = c(0, 1), null = NULL),
  band = list(alt = c(0.5, 2), null = NULL),
  interval_null = list(alt = c(0, Inf), null = c(0.9, 1.1))
)

rows <- lapply(seq_len(nrow(grid)), function(i) {
  g <- grid[i, ]
  h <- intervals[[as.character(g$hypotheses)]]
  log_bf <- tryCatch(
    onesd_test(
      n = g$n, s = sqrt(g$ratio), popsd = 1, u = g$u,
      alternative_interval = h$alt, null_interval = h$null, logarithm = TRUE
    ),
    error = function(e) NA_real_
  )
  data.frame(
    n = g$n, ratio = g$ratio, u = g$u,
    alt_lo = h$alt[1], alt_hi = h$alt[2],
    null_lo = if (is.null(h$null)) NA else h$null[1],
    null_hi = if (is.null(h$null)) NA else h$null[2],
    log_bf = sprintf("%.17g", log_bf)
  )
})
out <- do.call(rbind, rows)
write.csv(out, "bfvartest_onesd.csv", row.names = FALSE, quote = FALSE, na = "NA")
cat(nrow(out), "rows written to bfvartest_onesd.csv;", sum(out$log_bf == "NA"), "failed\n")

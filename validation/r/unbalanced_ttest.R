# Two-sample t-test Bayes factors for strongly unbalanced designs, from
# BayesFactor::ttest.tstat and the R bayesplay package, for
# bayesplay/tests/unbalanced_ttest_reference.rs. (bayesfactor_ttest.csv covers
# the nearly balanced designs 20/25 and 50/50; these check that
# NoncentralD2Likelihood combines n1 and n2 the same way, n = n1 n2 / (n1 + n2)
# and df = n1 + n2 - 2, when they differ a lot.)
#
# Regenerate from the repository root with:
#   make bayesplay/tests/data/unbalanced_ttest.csv
#
# Requires: BayesFactor (tested with 0.9.12-4.8) and bayesplay (0.9.4).

suppressMessages({
  library(BayesFactor)
  library(bayesplay)
})

designs <- list(c(3, 40), c(5, 200), c(100, 7), c(12, 1000))
t_values <- c(-2.5, 0.8, 3.1)
rscales <- c(0.707, 1)

rows <- list()
for (design in designs) for (t in t_values) for (r in rscales) {
  n1 <- design[1]
  n2 <- design[2]
  bf <- ttest.tstat(t, n1, n2, rscale = r)$bf
  n <- n1 * n2 / (n1 + n2)
  d <- t / sqrt(n)
  lik <- likelihood("noncentral_d2", d = d, n1 = n1, n2 = n2)
  h1 <- integral(lik * prior("cauchy", location = 0, scale = r))
  h0 <- integral(lik * prior("point", point = 0))
  rows[[length(rows) + 1]] <- data.frame(
    t = t, n1 = n1, n2 = n2, rscale = r,
    bayesfactor_logbf = sprintf("%.15g", bf),
    bayesplay_logbf = sprintf("%.15g", log(h1 / h0))
  )
}
out <- do.call(rbind, rows)
write.csv(out, "unbalanced_ttest.csv", row.names = FALSE, quote = FALSE)
cat(nrow(out), "rows written to unbalanced_ttest.csv\n")

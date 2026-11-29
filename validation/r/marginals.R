suppressMessages(library(bayesplay))
cases <- read.csv(file("stdin"), stringsAsFactors = FALSE)
out <- vapply(seq_len(nrow(cases)), function(i) {
  r <- cases[i, ]
  lik <- switch(r$lik,
    normal = likelihood("normal", mean = r$l1, sd = r$l2),
    student_t = likelihood("student_t", mean = r$l1, sd = r$l2, df = r$l3),
    noncentral_t = likelihood("noncentral_t", t = r$l1, df = r$l2),
    noncentral_d = likelihood("noncentral_d", d = r$l1, n = r$l2),
    noncentral_d2 = likelihood("noncentral_d2", d = r$l1, n1 = r$l2, n2 = r$l3),
    binomial = likelihood("binomial", successes = r$l1, trials = r$l2),
    NULL)
  range <- c(if (is.na(r$lo)) -Inf else r$lo, if (is.na(r$hi)) Inf else r$hi)
  pr <- tryCatch(switch(r$prior,
    normal = prior("normal", mean = r$p1, sd = r$p2, range = range),
    cauchy = prior("cauchy", location = r$p1, scale = r$p2, range = range),
    student_t = prior("student_t", mean = r$p1, sd = r$p2, df = r$p3, range = range),
    uniform = prior("uniform", min = r$p1, max = r$p2),
    point = prior("point", point = r$p1),
    beta = prior("beta", alpha = r$p1, beta = r$p2, range = c(if (is.na(r$lo)) 0 else r$lo, if (is.na(r$hi)) 1 else r$hi)),
    NULL), error = function(e) NULL)
  if (is.null(lik) || is.null(pr)) return(NA_real_)
  v <- tryCatch(suppressWarnings(as.numeric(integral(lik * pr))), error = function(e) NA_real_)
  if (is.finite(v) && v > 0) log(v) else NA_real_
}, 0.0)
write.csv(data.frame(r = sprintf("%.17g", out)), stdout(), row.names = FALSE, quote = FALSE)

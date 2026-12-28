# Step 8. Random-effects meta-analysis of the cohort-specific mortality models.
#
# Reads   the files written by steps 6 and 7
# Writes  <results>/mortality_meta.csv          42 axes per outcome and adjustment (Fig. 4a, Extended Data Fig. 3)
#         <results>/mortality_nonlinearity.csv  Wald tests of the pooled spline (Extended Data Fig. 4)
#         <results>/mortality_sex.csv           ratio of the hazard ratios in men and women
#         <results>/mortality_background.csv    hazard ratios of matched NREM and REM axes
#
# Run from the repository root:
#     conda run -n tmoss-r Rscript scripts/08_mortality_meta_analysis.R results

suppressPackageStartupMessages(library(data.table))
results <- commandArgs(trailingOnly = TRUE)[1]
axis <- c("signal", "background", "component")
bh <- function(p) p.adjust(p, method = "BH")

# Restricted maximum-likelihood random-effects estimate of a log hazard ratio.
pool <- function(log_hr, se) {
  fit <- meta::metagen(
    TE = log_hr, seTE = se, sm = "HR", common = FALSE, random = TRUE,
    method.tau = "REML", method.random.ci = "classic"
  )
  list(hr = exp(fit$TE.random), ci_low = exp(fit$lower.random), ci_high = exp(fit$upper.random),
       p = fit$pval.random, i2_percent = 100 * fit$I2)
}

# Main analysis. BH correction over the 42 axes within each outcome and adjustment.
cox <- fread(file.path(results, "mortality_cox.csv"))
meta <- cox[is.finite(log_hr), c(n = sum(n), n_events = sum(n_events), pool(log_hr, se)),
            by = c("outcome", "adjustment", axis)]
meta[, q := bh(p), by = .(outcome, adjustment)]
fwrite(meta, file.path(results, "mortality_meta.csv"))
print(meta[, .(axes = .N, significant = sum(q < 0.05)), by = .(outcome, adjustment)])

# Nonlinearity. The linear and nonlinear spline coefficients are pooled jointly.
pool_spline <- function(cohorts) {
  long <- data.frame(
    estimate = c(rbind(cohorts$beta_1, cohorts$beta_2)),
    term = factor(rep(c("linear", "nonlinear"), nrow(cohorts))),
    cohort = rep(cohorts$cohort, each = 2)
  )
  covariance <- lapply(seq_len(nrow(cohorts)), function(i) {
    with(cohorts[i], matrix(c(var_1, cov, cov, var_2), 2))
  })
  fit <- metafor::rma.mv(
    estimate, V = covariance, mods = ~ term - 1, random = ~ term | cohort, struct = "UN", data = long,
    control = list(optimizer = "nlminb", iter.max = 2000, eval.max = 4000, rel.tol = 1e-10)
  )
  beta <- as.vector(fit$beta)
  list(beta_linear = beta[1], beta_nonlinear = beta[2],
       p_overall = pchisq(drop(beta %*% solve(fit$vb, beta)), 2, lower.tail = FALSE),
       p_nonlinear = pchisq(beta[2]^2 / fit$vb[2, 2], 1, lower.tail = FALSE))
}
spline <- fread(file.path(results, "mortality_spline_cox.csv"))
nonlinearity <- spline[, pool_spline(.SD), by = c(axis, "knot_1", "knot_2", "knot_3")]
nonlinearity[, `:=`(q_overall = bh(p_overall), q_nonlinear = bh(p_nonlinear))]
fwrite(nonlinearity, file.path(results, "mortality_nonlinearity.csv"))
cat("Axes with q < 0.05 for nonlinearity:", sum(nonlinearity$q_nonlinear < 0.05), "\n")

# Sex. beta_2 is the log hazard ratio in men minus that in women.
sex <- fread(file.path(results, "mortality_sex_cox.csv"))[, pool(beta_2, sqrt(var_2)), by = axis]
sex[, q := bh(p)]
setnames(sex, "hr", "hr_ratio")
fwrite(sex, file.path(results, "mortality_sex.csv"))
cat("Smallest q for interaction with sex:", round(min(sex$q), 3), "\n")

# Sleep background. The REM axis is oriented like its matched NREM axis.
joint <- fread(file.path(results, "mortality_background_cox.csv"))
background <- joint[, {
  nrem <- pool(beta_1, sqrt(var_1))
  rem <- pool(beta_2, sqrt(var_2))
  difference <- pool(beta_1 - beta_2, sqrt(var_1 + var_2 - 2 * cov))
  list(hr_nrem = nrem$hr, hr_nrem_low = nrem$ci_low, hr_nrem_high = nrem$ci_high,
       hr_rem = rem$hr, hr_rem_low = rem$ci_low, hr_rem_high = rem$ci_high,
       hr_ratio = difference$hr, p = difference$p)
}, by = .(signal, nrem_component, rem_component, cosine)]
background[, q := bh(p)]
fwrite(background, file.path(results, "mortality_background.csv"))
cat("Matched pairs with different NREM and REM associations:", sum(background$q < 0.05), "of", nrow(background), "\n")

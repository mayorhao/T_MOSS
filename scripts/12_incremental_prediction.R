# Step 12. Added value of a response axis for predicting incident disease in MGH (Fig. 6c,d).
#
# For every axis-disease pair with q < 0.05 in step 11, five-year risk is
# predicted by five-fold cross-validation with and without the axis, given the
# same covariates. Pairs were selected in the same participants, so the gains
# are exploratory.
#
# Reads   <data>/mgh/cohort.csv, incident_phecodes.csv, <results>/scores/mgh.csv, incident_disease.csv
# Writes  <results>/incremental_prediction.csv
#
# Run from the repository root:
#     conda run -n tmoss-r Rscript scripts/12_incremental_prediction.R data results [jobs]

suppressPackageStartupMessages({
  library(data.table)
  library(survival)
})

HORIZON <- 5 * 365   # days
N_FOLDS <- 5
N_BOOTSTRAPS <- 2000
BASE_SEED <- 20260724

args <- commandArgs(trailingOnly = TRUE)
data_dir <- file.path(args[1], "mgh")
results <- args[2]
jobs <- if (length(args) > 2) as.integer(args[3]) else 1L

demographics <- c("age", "bmi", "sex", "race")
sleep_metrics <- list(
  NREM = c("ahi", "tst_min", "t90_pct", "arousal_index", "nrem_pct"),
  REM = c("ahi", "tst_min", "t90_pct", "arousal_index", "rem_pct")
)

cohort <- fread(file.path(data_dir, "cohort.csv"), colClasses = c(record_id = "character"))
follow_up <- fread(file.path(data_dir, "incident_phecodes.csv"), colClasses = c(record_id = "character"))
scores <- fread(file.path(results, "scores", "mgh.csv"), colClasses = c(record_id = "character"))
pairs <- fread(file.path(results, "incident_disease.csv"),
               colClasses = c(phecode = "character"))
pairs <- pairs[q < 0.05]
if (nrow(pairs) == 0) {
  cat("No axis-disease pairs to evaluate\n")
  quit()
}

standardize <- function(x) {
  limits <- quantile(x, c(0.01, 0.99))
  x <- pmin(pmax(x, limits[1]), limits[2])
  (x - mean(x)) / sqrt(mean((x - mean(x))^2))
}

# One reproducible random seed per axis-disease pair.
pair_seed <- function(pair) {
  key <- paste(pair$phecode, pair$signal, pair$background, paste0("c", pair$component), sep = "|")
  hash <- digest::digest(key, algo = "sha256", serialize = FALSE)
  (BASE_SEED + as.numeric(paste0("0x", substr(hash, 1, 8)))) %% (2^31 - 1)
}

pair_data <- function(pair) {
  covariates <- c(demographics, sleep_metrics[[pair$background]])
  outcome <- follow_up[, c("record_id", paste0(pair$phecode, c("_time", "_event"))), with = FALSE]
  setnames(outcome, c("record_id", "time", "status"))
  score <- scores[signal == pair$signal & background == pair$background,
                  c("record_id", pair$component), with = FALSE]
  setnames(score, c("record_id", "pc"))
  data <- merge(outcome, cohort[, c("record_id", covariates), with = FALSE], by = "record_id")
  data <- na.omit(merge(data, score, by = "record_id"))[time > 0]
  for (metric in setdiff(covariates, demographics)) set(data, j = metric, value = standardize(data[[metric]]))
  data[, `:=`(sex = factor(sex), race = factor(race))]
  setorder(data, record_id)
  list(data = data, covariates = covariates)
}

# Folds are balanced for five-year events, five-year survivors and early censoring.
assign_folds <- function(time, status, seed) {
  stratum <- ifelse(status == 1 & time <= HORIZON, 1, ifelse(time > HORIZON, 2, 3))
  set.seed(seed)
  fold <- integer(length(time))
  for (level in 1:3) {
    members <- which(stratum == level)
    if (length(members) < N_FOLDS) stop("too few participants for cross-validation")
    fold[members] <- sample(rep(seq_len(N_FOLDS), length.out = length(members)))
  }
  fold
}

# Returns NULL when the model does not converge or outcomes are separated.
fit_risk <- function(terms, train, test) {
  warnings <- character()
  fit <- withCallingHandlers(
    coxph(reformulate(terms, "Surv(time, status)"), data = train, x = TRUE, y = TRUE),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  failed <- any(grepl("converg|separation|non-unique|infinite", warnings, ignore.case = TRUE))
  if (failed || !all(is.finite(coef(fit)))) return(NULL)
  as.numeric(riskRegression::predictRisk(fit, newdata = as.data.frame(test), times = HORIZON))
}

out_of_fold_risk <- function(data, covariates, seed) {
  for (offset in 0:100) {  # draw new folds only if a model fails
    fold <- assign_folds(data$time, data$status, max((seed + offset) %% (2^31 - 1), 1))
    data[, `:=`(risk_without = NA_real_, risk_with = NA_real_)]
    for (k in seq_len(N_FOLDS)) {
      without <- fit_risk(covariates, data[fold != k], data[fold == k])
      with <- fit_risk(c(covariates, "pc"), data[fold != k], data[fold == k])
      if (is.null(without) || is.null(with)) break
      set(data, which(fold == k), "risk_without", without)
      set(data, which(fold == k), "risk_with", with)
    }
    if (!anyNA(data$risk_with)) return(data)
  }
  stop("cross-validation failed")
}

uno_c <- function(risk, time, status) {
  concordance(Surv(time, status) ~ risk, timewt = "n/G2", ymax = HORIZON, reverse = TRUE)$concordance
}

performance <- function(data) {
  without <- uno_c(data$risk_without, data$time, data$status)
  with <- uno_c(data$risk_with, data$time, data$status)
  c(uno_c_without = without, uno_c_with = with, delta_uno_c = with - without)
}

evaluate <- function(i) {
  pair <- as.list(pairs[i])
  seed <- pair_seed(pair)
  input <- pair_data(pair)
  data <- out_of_fold_risk(input$data, input$covariates, seed)
  estimate <- performance(data)

  # Paired bootstrap of participants, keeping the out-of-fold predictions fixed.
  set.seed(seed + 71)
  bootstrap <- replicate(N_BOOTSTRAPS, performance(data[sample.int(nrow(data), replace = TRUE)]))
  row <- data.table(
    phecode = pair$phecode, name = pair$name, category = pair$category,
    signal = pair$signal, background = pair$background, component = pair$component,
    n = nrow(data), n_events_5y = sum(data$status == 1 & data$time <= HORIZON)
  )
  for (metric in names(estimate)) {
    limits <- quantile(bootstrap[metric, ], c(0.025, 0.975), names = FALSE)
    row[, (paste0(metric, c("", "_ci_low", "_ci_high"))) := as.list(c(estimate[[metric]], limits))]
  }
  row[, p := 2 * pnorm(-abs(estimate[["delta_uno_c"]] / sd(bootstrap["delta_uno_c", ])))]
  row
}

table <- rbindlist(parallel::mclapply(seq_len(nrow(pairs)), evaluate, mc.cores = jobs, mc.preschedule = FALSE))
table[, q := p.adjust(p, method = "BH")]
fwrite(table, file.path(results, "incremental_prediction.csv"))
cat(nrow(table), "axis-disease pairs;", sum(table$delta_uno_c > 0), "positive gains,",
    sum(table$delta_uno_c > 0 & table$q < 0.05), "with q < 0.05\n")

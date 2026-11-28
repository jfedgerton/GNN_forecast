#!/usr/bin/env Rscript
# Conflict forecast, step 3 (Jared, 2026-11-28): out-of-sample MID onset
# with and without GNN embedding features.
#
# For split s and horizon h:
#   outcome   onset_h = any GML MID onset in years y+1..y+h
#   sample    dyad-years NOT in an ongoing MID at y (onset only)
#   train     y in [s - 20, s - h]  (outcome window ends by s: no future data)
#   test      y = s                 (outcome window s+1..s+h, never seen)
#   M0  logit on contig, lcapdist, cinc_ratio, alliance, joint_dem, major,
#       ns(peaceyrs, 3), plus dyadic node covariates at y (audit fix: the
#       encoder sees GDP, population and polity, so M0 must too):
#       min/max log GDP, min/max log population, min polity2, |polity2 gap|
#   M1  M0 + dot_obs_w{h} + dist_obs_w{h}  (observed embeddings, mean of y-h+1..y)
#   M2  M0 + dot_fc_h + dist_fc_h          (forecast embeddings, mean of y+1..y+h)
#   M3  M1 + forecast terms                (does the forecast add to today's?)
# PRIMARY comparison (declared before any run): ROC-AUC, M2 - M1, h = 5,
# all dyads, split by split. Everything else is secondary.
# Outcome windows that run past a dyad's last observed year (state exit) are
# NA, not 0 (audit fix: exit censoring).
# Covariates are measured at y only (leakage rule 2); alliance is also a
# GNN training layer, so it appears in every model.
# Metrics on the test rows: ROC-AUC and PR-AUC (average precision), for all
# dyads and for politically relevant dyads (contig or major); differences vs
# M0 and M2 - M1 with dyad bootstrap 95% intervals (500 draws, seed 123).
# The bootstrap resamples TEST dyads with the fitted models held fixed, so
# intervals reflect test-set sampling only, not estimation uncertainty
# (narrower than a full refit bootstrap; read them as a lower bound).
#
# Inputs : data/processed/conflict_dyads.csv (script 24),
#          outputs/conflict_forecast/emb_features_split{s}.csv.gz (script 25),
#          data/processed/node_features.csv (script 02)
# Output : outputs/conflict_forecast/conflict_auc.csv, conflict_coefs.csv

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
  library(splines)
})

set.seed(123)
args <- commandArgs(trailingOnly = TRUE)
splits <- if (length(args) >= 1) as.integer(strsplit(args[1], ",")[[1]]) else c(1990L, 1995L, 2000L)
horizons <- if (length(args) >= 2) as.integer(strsplit(args[2], ",")[[1]]) else c(5L, 10L)
in_dir <- Sys.getenv("CONFLICT_DIR", "outputs/conflict_forecast")
n_boot <- 500

roc_auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
pr_auc <- function(y, p) {
  # average precision at DISTINCT score thresholds (GPT audit fix: tied
  # scores no longer depend on row order). AP = sum_k (R_k - R_{k-1}) P_k
  # over thresholds k in decreasing score order.
  if (sum(y) == 0) return(NA_real_)
  th <- sort(unique(p), decreasing = TRUE)
  tp <- sapply(th, function(s) sum(y[p >= s])); n <- sapply(th, function(s) sum(p >= s))
  rec <- tp / sum(y); prec <- tp / n
  sum(diff(c(0, rec)) * prec)
}

cd <- read_csv("data/processed/conflict_dyads.csv", show_col_types = FALSE)
# coverage endpoint = last year with a NON-MISSING onset value (GPT audit fix:
# the last year with an onset would censor observed event-free years)
last_mid_year <- max(cd$year[!is.na(cd$gmlmidonset)])
# explicit coverage metadata wins if given (e.g. GML_COVERAGE_END=2014): if
# peacesciencer fills post-coverage years with 0 rather than NA, the rule
# above cannot see the end, so check the yearly counts printed below
if (nzchar(Sys.getenv("GML_COVERAGE_END"))) last_mid_year <- as.integer(Sys.getenv("GML_COVERAGE_END"))
print(cd %>% group_by(year) %>% summarise(onsets = sum(gmlmidonset, na.rm = TRUE),
                                          n_na = sum(is.na(gmlmidonset))) %>% tail(10))
cat("last year with GML MID coverage (non-missing onset):", last_mid_year, "\n")
if (any(cd$year > last_mid_year)) cat("  years after coverage are NA and dropped from outcomes\n")

# onset in y+1..y+h, computed within dyad; NA when the window passes the data
onset_window <- function(df, h) {
  df %>% arrange(ccode1, ccode2, year) %>% group_by(ccode1, ccode2) %>%
    mutate(onset_h = {
      v <- rep(NA_integer_, n())
      for (k in seq_len(n())) {
        yrs <- year[k] + seq_len(h)
        if (max(yrs) > last_mid_year) next
        inw <- year %in% yrs
        if (sum(inw) < h) next          # dyad not observed in every window year
        w <- gmlmidonset[inw]
        if (any(is.na(w))) next
        v[k] <- as.integer(any(w == 1))
      }
      v
    }) %>% ungroup()
}

nf <- read_csv(Sys.getenv("NODE_FEATURES", "data/processed/node_features.csv"),
               show_col_types = FALSE) %>%
  select(ccode, year, lp_gdp, lp_pop, polity2)
cd <- cd %>%
  left_join(nf %>% rename_with(~ paste0(.x, "1"), -c(ccode, year)), by = c("ccode1" = "ccode", "year")) %>%
  left_join(nf %>% rename_with(~ paste0(.x, "2"), -c(ccode, year)), by = c("ccode2" = "ccode", "year")) %>%
  mutate(gdp_min = pmin(lp_gdp1, lp_gdp2), gdp_max = pmax(lp_gdp1, lp_gdp2),
         pop_min = pmin(lp_pop1, lp_pop2), pop_max = pmax(lp_pop1, lp_pop2),
         pol_min = pmin(polity21, polity22), pol_gap = abs(polity21 - polity22))
stopifnot(!any(duplicated(cd[, c("ccode1", "ccode2", "year")])))
node_terms <- c("gdp_min", "gdp_max", "pop_min", "pop_max", "pol_min", "pol_gap")
f0 <- paste("onset_h ~ contig + lcapdist + cinc_ratio + alliance + joint_dem + major + ns(peaceyrs, 3) +",
            paste(node_terms, collapse = " + "))
res <- list(); coefs <- list()
for (s in splits) {
  ef <- read_csv(file.path(in_dir, sprintf("emb_features_split%d.csv.gz", s)), show_col_types = FALSE)
  for (h in horizons) {
    if (s + h > last_mid_year) { cat("skip split", s, "h", h, ": window passes MID data\n"); next }
    d <- cd %>% filter(year >= s - 20, year <= s + h) %>% onset_window(h) %>%
      filter(year <= s) %>%
      filter(gmlmidongoing == 0 | is.na(gmlmidongoing)) %>%
      inner_join(ef, by = c("year", "ccode1", "ccode2")) %>%
      select(-dot_obs, -dist_obs) %>%
      rename(dot_fc = !!paste0("dot_fc_h", h), dist_fc = !!paste0("dist_fc_h", h),
             dot_obs = !!paste0("dot_obs_w", h), dist_obs = !!paste0("dist_obs_w", h)) %>%
      drop_na(onset_h, contig, lcapdist, cinc_ratio, alliance, joint_dem, major, peaceyrs,
              all_of(node_terms), dot_obs, dist_obs, dot_fc, dist_fc)
    # standardise embedding terms on the training rows
    tr_idx <- d$year <= s - h
    for (v in c("dot_obs", "dist_obs", "dot_fc", "dist_fc", node_terms)) {
      mu <- mean(d[[v]][tr_idx]); sdv <- sd(d[[v]][tr_idx])
      d[[v]] <- (d[[v]] - mu) / sdv
    }
    train <- d[tr_idx, ]; test <- d[d$year == s, ]
    forms <- list(M0 = f0,
                  M1 = paste(f0, "+ dot_obs + dist_obs"),
                  M2 = paste(f0, "+ dot_fc + dist_fc"),
                  M3 = paste(f0, "+ dot_obs + dist_obs + dot_fc + dist_fc"))
    pred <- list()
    for (m in names(forms)) {
      fit <- glm(as.formula(forms[[m]]), data = train, family = binomial())
      pred[[m]] <- predict(fit, newdata = test, type = "response")
      cf <- summary(fit)$coefficients
      coefs[[length(coefs) + 1]] <- tibble(split = s, horizon = h, model = m, term = rownames(cf),
                                           estimate = cf[, 1], se = cf[, 2], p = cf[, 4])
    }
    for (samp in c("all", "politically_relevant")) {
      keep <- if (samp == "all") rep(TRUE, nrow(test)) else (test$contig == 1 | test$major == 1)
      y <- test$onset_h[keep]; P <- lapply(pred, function(p) p[keep])
      dy <- paste(test$ccode1[keep], test$ccode2[keep])
      met <- sapply(P, function(p) c(roc = roc_auc(y, p), pr = pr_auc(y, p)))
      # dyad bootstrap of differences
      bt <- replicate(n_boot, {
        i <- sample.int(length(y), replace = TRUE)
        sapply(P, function(p) c(roc_auc(y[i], p[i]), pr_auc(y[i], p[i])))
      })
      for (m in names(forms)) {
        for (k in 1:2) {
          met_name <- c("roc_auc", "pr_auc")[k]
          d0 <- bt[k, m, ] - bt[k, "M0", ]; d1 <- bt[k, m, ] - bt[k, "M1", ]
          res[[length(res) + 1]] <- tibble(
            split = s, horizon = h, sample = samp, model = m, metric = met_name,
            value = met[k, m], n_test = length(y), n_events = sum(y),
            diff_vs_M0 = met[k, m] - met[k, "M0"],
            diff_vs_M0_lo = quantile(d0, .025, na.rm = TRUE), diff_vs_M0_hi = quantile(d0, .975, na.rm = TRUE),
            diff_vs_M1 = met[k, m] - met[k, "M1"],
            diff_vs_M1_lo = quantile(d1, .025, na.rm = TRUE), diff_vs_M1_hi = quantile(d1, .975, na.rm = TRUE))
        }
      }
    }
    cat("split", s, "h", h, ": train", nrow(train), "test", nrow(test),
        "events", sum(test$onset_h), "\n")
  }
}
res <- bind_rows(res); coefs <- bind_rows(coefs)
res <- res %>% mutate(primary = metric == "roc_auc" & model == "M2" & horizon == 5 & sample == "all")
write_csv(res, file.path(in_dir, "conflict_auc.csv"))
write_csv(coefs, file.path(in_dir, "conflict_coefs.csv"))
print(res %>% filter(sample == "all") %>%
        select(split, horizon, model, metric, value, diff_vs_M0, diff_vs_M1), n = 100)

#!/usr/bin/env Rscript
# Conflict forecast outcome (Jared, 2026-11-28): dyadic MID onset with the
# standard dyadic covariates, for the M0/M1/M2 comparison in script 26.
# Runs on Roar with module r/4.2.1 (peacesciencer 1.2.0 in the user library).
#
# Output: data/processed/conflict_dyads.csv, one row per undirected COW
# dyad-year 1946-2016 (ccode1 < ccode2). GML MID coverage ends earlier
# (about 2010-2014 depending on the peacesciencer version); script 26 finds
# the last year with an onset and drops outcome windows that pass it.
#   gmlmidonset, gmlmidongoing   GML MID onset / ongoing in that year
#   contig                        direct contiguity (land or <= 400 miles water)
#   lcapdist                      log capital distance
#   cinc_ratio                    max(cinc) / (cinc1 + cinc2)  (power preponderance)
#   alliance                      any ATOP alliance (defense, offense, neutrality,
#                                 non-aggression, consultation). GPT audit fix: add_cow_alliance()
#                                 is disabled in peacesciencer 1.2.0, and the GNN alliance layers
#                                 are ATOP (script 03b), so ATOP keeps the definitions consistent.
#   joint_dem                     both v2x_polyarchy >= 0.5
#   major                         at least one COW major power
#   peaceyrs                      years since the dyad's last MID onset (or since 1946)
#                                 Caveat: left-censored at 1946 (pre-1946 MIDs are not
#                                 counted) and counts years before the dyad existed as
#                                 peace; the spline in script 26 absorbs some of this.

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(peacesciencer)
})

out <- "data/processed/conflict_dyads.csv"

dy <- create_dyadyears(system = "cow", directed = FALSE, subset_years = 1946:2016) %>%
  add_gml_mids() %>%
  add_contiguity() %>%
  add_capital_distance() %>%
  add_nmc() %>%
  add_atop_alliance() %>%
  add_democracy() %>%
  add_cow_majors()

stopifnot(all(c("gmlmidonset", "gmlmidongoing") %in% names(dy)))
stopifnot(all(c("atop_defense", "atop_offense", "atop_neutral", "atop_nonagg", "atop_consul") %in% names(dy)))
dy <- dy %>%
  transmute(
    year, ccode1 = as.integer(ccode1), ccode2 = as.integer(ccode2),
    gmlmidonset = as.integer(gmlmidonset), gmlmidongoing = as.integer(gmlmidongoing),
    contig = as.integer(conttype %in% 1:5),
    lcapdist = log1p(capdist),
    cinc_ratio = pmax(cinc1, cinc2) / (cinc1 + cinc2),
    alliance = as.integer(pmax(atop_defense, atop_offense, atop_neutral, atop_nonagg, atop_consul,
                               na.rm = TRUE) > 0),
    joint_dem = as.integer(v2x_polyarchy1 >= 0.5 & v2x_polyarchy2 >= 0.5),
    major = as.integer(cowmaj1 == 1 | cowmaj2 == 1)
  ) %>%
  arrange(ccode1, ccode2, year) %>%
  group_by(ccode1, ccode2) %>%
  mutate(
    last_onset = cummax(ifelse(gmlmidonset == 1, year, 1945L)),
    # years since the last onset BEFORE this year (lag, so onset years do not reset to 0)
    peaceyrs = year - lag(last_onset, default = 1945L)
  ) %>%
  ungroup() %>%
  select(-last_onset)

stopifnot(all(dy$ccode1 < dy$ccode2))
stopifnot(!any(duplicated(dy[, c("ccode1", "ccode2", "year")])))
write_csv(dy, out)
cat("wrote", nrow(dy), "dyad-years to", out, "\n")
print(dy %>% summarise(onset_rate = mean(gmlmidonset, na.rm = TRUE),
                       last_year_with_onset = max(year[gmlmidonset == 1], na.rm = TRUE),
                       na_cinc = mean(is.na(cinc_ratio)), na_dem = mean(is.na(joint_dem))))

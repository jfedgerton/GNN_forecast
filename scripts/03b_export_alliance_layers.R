#!/usr/bin/env Rscript
# 03b_export_alliance_layers.R  (added 2026-11-27)
#
# Writes ONLY the two separate ATOP alliance layers:
#   data/processed/layer_defensive_alliances.csv
#   data/processed/layer_offensive_alliances.csv
#
# Why a separate script: 03_export_peacesciencer_layers.R also rewrites
# contiguity, IGO, trade, DCA and the combined alliance file. Rerunning
# all of 03 to get the two alliance files would silently replace inputs
# that nothing else in this fix touches (and that may change if the
# installed peacesciencer version differs from the one used in April).
# This script uses the same dyad universe and the same tie definitions
# as 03 (lines 23-96), including 03's capdist > 0 filter, minus the
# capdist-residualised "_weighted" files, which the GNN pipeline does not
# read. All checks run BEFORE anything is written.
#
# Output format matches the other layer files: one row per undirected
# dyad-year (ccode1 < ccode2), columns year, source_ccode, target_ccode,
# tie. diagnostic_v3.build_sparse_dataset mirrors edges on load.

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
})

if (!requireNamespace("peacesciencer", quietly = TRUE)) {
  stop("Install peacesciencer first: remotes::install_github('svmiller/peacesciencer')")
}
# Attach (not just load) peacesciencer: in v1.2.0 create_dyadyears() finds
# the lazy dataset `false_cow_dyads` through the search path, so a fresh
# Rscript process fails with "object 'false_cow_dyads' not found" unless the
# package is attached (reproduced in the GPT audit, 2026-11-28).
suppressPackageStartupMessages(library(peacesciencer))

start_year <- 1900
end_year <- as.integer(format(Sys.Date(), "%Y"))
out_dir <- "data/processed"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

dy <- peacesciencer::create_dyadyears(system = "cow", directed = FALSE) %>%
  filter(year >= start_year, year <= end_year) %>%
  transmute(year = year, ccode1 = as.integer(ccode1), ccode2 = as.integer(ccode2)) %>%
  peacesciencer::add_capital_distance() %>%
  filter(capdist > 0) %>%
  select(year, ccode1, ccode2)

dy_atop <- dy %>% peacesciencer::add_atop_alliance()

if (!all(c("atop_defense", "atop_offense") %in% names(dy_atop))) {
  stop("add_atop_alliance() did not return atop_defense/atop_offense. Columns: ",
       paste(names(dy_atop), collapse = ", "))
}

dy_def <- dy_atop %>%
  mutate(tie = as.numeric(atop_defense == 1)) %>%
  filter(!is.na(tie)) %>%
  transmute(year, source_ccode = ccode1, target_ccode = ccode2, tie)

dy_off <- dy_atop %>%
  mutate(tie = as.numeric(atop_offense == 1)) %>%
  filter(!is.na(tie)) %>%
  transmute(year, source_ccode = ccode1, target_ccode = ccode2, tie)

stopifnot(all(dy_def$source_ccode < dy_def$target_ccode))
stopifnot(all(dy_off$source_ccode < dy_off$target_ccode))

# ---- checks before writing ----
n_def <- sum(dy_def$tie > 0)
n_off <- sum(dy_off$tie > 0)
pos <- function(d) d %>% filter(tie > 0) %>% select(year, source_ccode, target_ccode)
n_both <- nrow(inner_join(pos(dy_def), pos(dy_off), by = c("year", "source_ccode", "target_ccode")))
cat(sprintf("defensive ties: %d | offensive ties: %d | in both: %d\n", n_def, n_off, n_both))
if (n_def == n_off && n_both == n_def) {
  stop("Defensive and offensive layers are identical; check ATOP columns.")
}

combined_path <- file.path(out_dir, "layer_alliances_defensive_offensive_undirected.csv")
if (file.exists(combined_path)) {
  comb <- read_csv(combined_path, show_col_types = FALSE) %>%
    filter(tie > 0) %>% select(year, source_ccode, target_ccode)
  uni <- bind_rows(pos(dy_def), pos(dy_off)) %>% distinct()
  only_new <- nrow(anti_join(uni, comb, by = c("year", "source_ccode", "target_ccode")))
  only_old <- nrow(anti_join(comb, uni, by = c("year", "source_ccode", "target_ccode")))
  cat(sprintf("def U off vs combined file: %d only in new, %d only in combined (of %d / %d)\n",
              only_new, only_old, nrow(uni), nrow(comb)))
  if (only_new + only_old > 0.01 * nrow(comb)) {
    stop("def U off differs from the combined alliance file by more than 1%; ",
         "peacesciencer/ATOP version may differ from April's. Inspect before use.")
  }
  # def == combined is only a bug if offense has ties that defense lacks
  off_only <- nrow(anti_join(pos(dy_off), pos(dy_def), by = c("year", "source_ccode", "target_ccode")))
  if (n_def == nrow(comb) && off_only > 0) {
    stop("Defensive layer equals the combined file although ", off_only,
         " offensive ties are not defensive; bug not fixed.")
  }
}

write_csv(dy_def, file.path(out_dir, "layer_defensive_alliances.csv"))
write_csv(dy_off, file.path(out_dir, "layer_offensive_alliances.csv"))
cat("Wrote layer_defensive_alliances.csv and layer_offensive_alliances.csv\n")

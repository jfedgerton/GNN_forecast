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
# as 03 (lines 53-96), minus the capdist-residualised "_weighted" files,
# which the GNN pipeline does not read.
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

start_year <- 1900
end_year <- as.integer(format(Sys.Date(), "%Y"))
out_dir <- "data/processed"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

dy <- peacesciencer::create_dyadyears(system = "cow", directed = "undirected") %>%
  filter(year >= start_year, year <= end_year) %>%
  transmute(year = year, ccode1 = as.integer(ccode1), ccode2 = as.integer(ccode2))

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

write_csv(dy_def, file.path(out_dir, "layer_defensive_alliances.csv"))
write_csv(dy_off, file.path(out_dir, "layer_offensive_alliances.csv"))

# Sanity report: the two layers must differ, otherwise the bug this
# script exists to fix is still present.
n_def <- sum(dy_def$tie > 0)
n_off <- sum(dy_off$tie > 0)
n_both <- dy_def %>% filter(tie > 0) %>%
  inner_join(dy_off %>% filter(tie > 0), by = c("year", "source_ccode", "target_ccode")) %>%
  nrow()
cat(sprintf("defensive ties: %d | offensive ties: %d | in both: %d\n", n_def, n_off, n_both))
if (n_def == n_off && n_both == n_def) {
  stop("Defensive and offensive layers are identical; check ATOP columns.")
}

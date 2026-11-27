#!/usr/bin/env Rscript
# 02b_patch_capital_coords.R  (added 2026-11-27)
#
# Fills the lat/lon columns of an EXISTING node_features.csv without
# rebuilding the other columns. Use this instead of rerunning script 02
# when you want every other feature to stay byte-identical to the
# May 2026 build (a newer peacesciencer could shift SDP/Polity values).
#
# Writes a backup first: node_features_pre_latlon.csv (refuses to
# overwrite an existing backup).
#
# Usage: Rscript scripts/02b_patch_capital_coords.R [path]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
})
set.seed(123)

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "data/processed/node_features.csv"
backup <- sub("\\.csv$", "_pre_latlon.csv", path)
if (file.exists(backup)) stop("Backup already exists: ", backup, " (not overwriting)")

nf <- read_csv(path, show_col_types = FALSE)
stopifnot(all(c("ccode", "year", "lat", "lon") %in% names(nf)))
file.copy(path, backup)

source(file.path("scripts", "R", "capital_coords.R"))
coords <- get_capital_coords(min(nf$year), max(nf$year))

out <- nf %>%
  select(-lat, -lon) %>%
  left_join(coords, by = c("ccode", "year")) %>%
  rename(lat = capcity_lat, lon = capcity_lon) %>%
  select(all_of(names(nf)))

stopifnot(nrow(out) == nrow(nf))
miss <- mean(is.na(out$lat))
cat(sprintf("lat/lon missing after patch: %.1f%% of rows\n", 100 * miss))
if (miss > 0.05) stop("More than 5% missing; inspect scripts/R/capital_coords.R output.")
write_csv(out, path)
cat("Wrote", path, "(backup at", backup, ")\n")

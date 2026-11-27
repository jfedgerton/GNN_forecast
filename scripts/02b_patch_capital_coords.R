#!/usr/bin/env Rscript
# 02b_patch_capital_coords.R  (added 2026-11-27, revised after audit)
#
# Fills the lat/lon columns of an EXISTING node_features.csv without
# rebuilding the other columns, so the other features keep the values
# from the May 2026 build.
#
# Order of operations (safe to rerun):
#   1. read the CSV and compute coordinates; validate (<= 5% missing);
#   2. if lat/lon are already filled and equal to the new values, exit 0;
#   3. back up the ORIGINAL file once to node_features_pre_latlon.csv
#      (an existing backup is kept, never overwritten);
#   4. write to a temp file, check the non-lat/lon columns are unchanged,
#      then rename over the original.
#
# Usage: Rscript scripts/02b_patch_capital_coords.R [path]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
})

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "data/processed/node_features.csv"
backup <- sub("\\.csv$", "_pre_latlon.csv", path)

nf <- read_csv(path, show_col_types = FALSE, guess_max = 1e6)
stopifnot(all(c("ccode", "year", "lat", "lon") %in% names(nf)))

source(file.path("scripts", "R", "capital_coords.R"))
coords <- get_capital_coords(min(nf$year), max(nf$year))

out <- nf %>%
  select(-lat, -lon) %>%
  left_join(coords, by = c("ccode", "year")) %>%
  rename(lat = capcity_lat, lon = capcity_lon) %>%
  select(all_of(names(nf)))

stopifnot(nrow(out) == nrow(nf))
miss <- mean(is.na(out$lat))
cat(sprintf("lat/lon missing after patch: %.2f%% of rows\n", 100 * miss))
miss_by_year <- out %>% group_by(year) %>% summarise(m = mean(is.na(lat)))
if (miss > 0.05 || any(miss_by_year$m > 0.10)) {
  print(miss_by_year %>% filter(m > 0.10))
  stop("Too many missing coordinates; inspect scripts/R/capital_coords.R output.")
}

# Already patched = identical coordinates (NA in the same places; up to 5%
# NA is allowed after a patch, so do not require zero NA).
already <- identical(is.na(nf$lat), is.na(out$lat)) &&
  isTRUE(all.equal(nf$lat, out$lat, tolerance = 1e-6)) &&
  isTRUE(all.equal(nf$lon, out$lon, tolerance = 1e-6))
if (already) {
  cat("lat/lon already patched; nothing to do.\n")
  quit(status = 0)
}

if (!file.exists(backup)) {
  stopifnot(file.copy(path, backup))
  cat("Backup written:", backup, "\n")
} else {
  cat("Backup already exists, kept as is:", backup, "\n")
}

tmp <- paste0(path, ".tmp")
write_csv(out, tmp)
chk <- read_csv(tmp, show_col_types = FALSE, guess_max = 1e6)
other <- setdiff(names(nf), c("lat", "lon"))
stopifnot(isTRUE(all.equal(as.data.frame(chk[other]), as.data.frame(nf[other]),
                           tolerance = 1e-9, check.attributes = FALSE)))
stopifnot(file.rename(tmp, path))
cat("Wrote", path, "\n")

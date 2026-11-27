# capital_coords.R  (added 2026-11-27)
#
# get_capital_coords(start_year, end_year) -> tibble(ccode, year,
#   capcity_lat, capcity_lon), one row per COW state-year.
#
# Source: peacesciencer::capitals (the table add_capital_distance() uses).
# UNVERIFIED on Roar: the exact column names in the installed version.
# The function looks for common spellings and STOPS with the column list
# if it cannot find them, instead of returning NA silently.
# If the table carries start/end years (capital moves, e.g. Brazil 1960,
# Nigeria 1991, Pakistan 1959-), coordinates are assigned by year.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})

.pick_col <- function(df, candidates, what) {
  hit <- intersect(candidates, names(df))
  if (length(hit) == 0) {
    stop(sprintf("capital table has no %s column. Looked for: %s. Columns present: %s",
                 what, paste(candidates, collapse = ", "),
                 paste(names(df), collapse = ", ")))
  }
  hit[1]
}

get_capital_coords <- function(start_year, end_year) {
  caps <- tryCatch(
    get("capitals", envir = asNamespace("peacesciencer")),
    error = function(e) stop("peacesciencer::capitals not found: ", conditionMessage(e))
  )
  caps <- as_tibble(caps)

  c_cc  <- .pick_col(caps, c("ccode", "ccode1"), "ccode")
  c_lat <- .pick_col(caps, c("lat", "latitude", "caplat", "capital_lat"), "latitude")
  c_lon <- .pick_col(caps, c("lng", "lon", "long", "longitude", "caplong", "capital_lon"), "longitude")
  c_sy  <- intersect(c("styear", "startyear", "start_year", "year_start"), names(caps))
  c_ey  <- intersect(c("endyear", "end_year", "year_end"), names(caps))

  caps2 <- caps %>%
    transmute(ccode = as.integer(.data[[c_cc]]),
              capcity_lat = as.numeric(.data[[c_lat]]),
              capcity_lon = as.numeric(.data[[c_lon]]),
              styear = if (length(c_sy)) as.integer(.data[[c_sy[1]]]) else NA_integer_,
              endyear = if (length(c_ey)) as.integer(.data[[c_ey[1]]]) else NA_integer_)

  if (any(abs(caps2$capcity_lat) > 90, na.rm = TRUE) ||
      any(abs(caps2$capcity_lon) > 180, na.rm = TRUE)) {
    stop("capital coordinates out of range; lat/lon columns may be swapped or projected.")
  }

  grid <- tidyr::expand_grid(ccode = unique(caps2$ccode), year = start_year:end_year)

  if (length(c_sy) && length(c_ey)) {
    out <- grid %>%
      inner_join(caps2, by = "ccode", relationship = "many-to-many") %>%
      filter(is.na(styear) | year >= styear,
             is.na(endyear) | year <= endyear) %>%
      group_by(ccode, year) %>%
      slice(1) %>%                 # if periods overlap, keep the first listed
      ungroup()
  } else {
    out <- grid %>% left_join(caps2 %>% distinct(ccode, .keep_all = TRUE), by = "ccode")
  }
  out %>% select(ccode, year, capcity_lat, capcity_lon)
}

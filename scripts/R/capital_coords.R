# capital_coords.R  (added 2026-11-27, revised after audit)
#
# get_capital_coords(start_year, end_year) -> tibble(ccode, year,
#   capcity_lat, capcity_lon), one row per state-year.
#
# Source: peacesciencer::cow_capitals (the table add_capital_distance()
# uses; `capitals` was removed in peacesciencer 0.6.0). Verified columns
# in v1.2.9: ccode, statenme, capital, stdate, enddate (Date), lat, lng.
#
# Rules:
#   * A capital is assigned to a year if it held on 1 January of that
#     year (matches add_capital_distance(transsum = "jan1")). So Brazil is
#     Rio de Janeiro in 1960 and Brasilia from 1961. A state entering
#     mid-year gets the first capital in force that year.
#   * Years after the table's coverage end (2024-12-31) carry the last
#     known capital forward.
#   * Brasilia is stored at Brazil's centroid in the source table; it is
#     overridden with the city's coordinates (-15.79, -47.88).
# Stops loudly (no silent NA fallback) if the table or columns are missing.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})

get_capital_coords <- function(start_year, end_year) {
  caps <- tryCatch(
    peacesciencer::cow_capitals,
    error = function(e) stop("peacesciencer::cow_capitals not found: ", conditionMessage(e))
  )
  need <- c("ccode", "capital", "stdate", "enddate", "lat", "lng")
  miss <- setdiff(need, names(caps))
  if (length(miss) > 0) {
    stop("cow_capitals lacks columns: ", paste(miss, collapse = ", "),
         ". Columns present: ", paste(names(caps), collapse = ", "))
  }

  caps2 <- as_tibble(caps) %>%
    transmute(ccode = as.integer(ccode),
              capital = as.character(capital),
              stdate = as.Date(stdate),
              enddate = as.Date(enddate),
              capcity_lat = as.numeric(lat),
              capcity_lon = as.numeric(lng)) %>%
    # Brasilia: identified by ccode and start date (ASCII-safe; no regex
    # on the accented name, which can fail under LANG=C).
    mutate(is_bsb = ccode == 140L & stdate >= as.Date("1960-01-01"),
           capcity_lat = ifelse(is_bsb, -15.79, capcity_lat),
           capcity_lon = ifelse(is_bsb, -47.88, capcity_lon)) %>%
    select(-is_bsb)

  if (any(abs(caps2$capcity_lat) > 90, na.rm = TRUE) ||
      any(abs(caps2$capcity_lon) > 180, na.rm = TRUE)) {
    stop("capital coordinates out of range; lat/lon may be swapped or projected.")
  }

  coverage_end <- as.integer(format(max(caps2$enddate, na.rm = TRUE), "%Y"))
  grid <- tidyr::expand_grid(ccode = unique(caps2$ccode), year = start_year:end_year) %>%
    mutate(jan1 = as.Date(sprintf("%d-01-01", pmin(year, coverage_end))),
           dec31 = as.Date(sprintf("%d-12-31", pmin(year, coverage_end))))

  joined <- grid %>% inner_join(caps2, by = "ccode", relationship = "many-to-many")
  on_jan1 <- joined %>%
    filter(stdate <= jan1, is.na(enddate) | enddate >= jan1) %>%
    arrange(ccode, year, stdate) %>%
    group_by(ccode, year) %>%
    slice_tail(n = 1) %>%          # latest capital in force on 1 Jan
    ungroup()
  # Entry years with a mid-year stdate have no capital on 1 January; use the
  # first capital in force at any point that year (re-audit 2026-11-27).
  in_year <- joined %>%
    anti_join(on_jan1, by = c("ccode", "year")) %>%
    filter(stdate <= dec31, is.na(enddate) | enddate >= jan1) %>%
    arrange(ccode, year, stdate) %>%
    group_by(ccode, year) %>%
    slice_head(n = 1) %>%
    ungroup()
  out <- bind_rows(on_jan1, in_year) %>%
    arrange(ccode, year) %>%
    select(ccode, year, capcity_lat, capcity_lon)

  # Known-point checks: Washington DC, and Brasilia after the move.
  us <- out %>% filter(ccode == 2) %>% slice(1)
  if (nrow(us) == 1 && abs(us$capcity_lat - 38.9) > 1) {
    stop("USA capital latitude is ", us$capcity_lat, ", expected ~38.9; check lat/lng columns.")
  }
  br <- out %>% filter(ccode == 140, year == 1970)
  if (nrow(br) == 1 && abs(br$capcity_lat - (-15.79)) > 0.5) {
    stop("Brazil 1970 capital latitude is ", br$capcity_lat, ", expected Brasilia (-15.79).")
  }
  out
}

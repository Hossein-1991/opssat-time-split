# Why might a time split be harder? Neighbours, sampling rate, feature drift.

# Seconds between each test segment and the closest training segment on the
# same channel. Segments on a channel never overlap, so the closest one is the
# previous or the next in time. Inf when the channel has no training segment.
nearest_train_gap <- function(start_s, end_s, is_train) {
  stopifnot(length(start_s) == length(end_s), length(start_s) == length(is_train))
  train_start <- sort(start_s[is_train == 1])
  train_end <- sort(end_s[is_train == 1])
  test <- is_train == 0
  if (length(train_start) == 0) return(rep(Inf, sum(test)))
  position <- findInterval(start_s[test], train_start)
  before <- start_s[test] - c(-Inf, train_end)[position + 1]
  after <- c(train_start, Inf)[position + 1] - end_s[test]
  pmin(before, after)
}

# Share of test segments with a training neighbour at most `within_s` away.
summarise_proximity <- function(features, splits, within_s = 60) {
  splits |>
    dplyr::inner_join(features[, c("segment", "channel", "start_s", "end_s")],
                      by = "segment", relationship = "many-to-one") |>
    dplyr::group_by(design, kind, split, channel) |>
    dplyr::reframe(gap_s = nearest_train_gap(start_s, end_s, is_train)) |>
    dplyr::group_by(design, kind, split) |>
    dplyr::summarise(share = mean(gap_s <= within_s), median_gap_s = median(gap_s), .groups = "drop") |>
    dplyr::group_by(design, kind) |>
    dplyr::summarise(n_splits = dplyr::n(), share = mean(share),
                     median_gap_s = median(median_gap_s), .groups = "drop")
}

# Segments, anomalies and sampling rate per campaign and channel.
summarise_campaigns <- function(features, cutoff) {
  cutoff_s <- as.numeric(as.POSIXct(cutoff, tz = "UTC"))
  features |>
    dplyr::mutate(campaign = ifelse(start_s < cutoff_s, "Jan/Feb 2022", "June 2022")) |>
    dplyr::group_by(channel, campaign, sampling) |>
    dplyr::summarise(n = dplyr::n(), anomalies = sum(anomaly), .groups = "drop")
}

# Two-sample Kolmogorov-Smirnov distance: 0 = same distribution, 1 = disjoint.
ks_distance <- function(a, b) {
  stopifnot(length(a) > 0, length(b) > 0, !anyNA(a), !anyNA(b))
  grid <- sort(unique(c(a, b)))
  max(abs(ecdf(a)(grid) - ecdf(b)(grid)))
}

# Drift of each feature between campaigns, among *normal* segments only and
# within channel, so neither anomalies nor the channel mix can cause it.
summarise_drift <- function(features, variant, feature_names, cutoff, min_n = 15) {
  cutoff_s <- as.numeric(as.POSIXct(cutoff, tz = "UTC"))
  normal <- features[features$anomaly == 0, ]
  early <- normal$start_s < cutoff_s
  channels <- sort(unique(normal$channel))
  enough <- vapply(channels, function(ch) {
    min(sum(normal$channel == ch & early), sum(normal$channel == ch & !early)) >= min_n
  }, logical(1))
  grid <- expand.grid(feature = feature_names, channel = channels[enough], stringsAsFactors = FALSE)
  grid$ks <- mapply(function(feature, ch) {
    here <- normal$channel == ch
    ks_distance(normal[[feature]][here & early], normal[[feature]][here & !early])
  }, grid$feature, grid$channel)
  grid$variant <- variant
  grid
}

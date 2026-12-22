# Audit: do our recomputed features agree with the authors' published file?

# One row per feature: how many segments differ, and by how much.
audit_features <- function(ours, published, feature_names, rel_tol = 1e-6, abs_tol = 1e-15) {
  stopifnot(
    nrow(ours) == nrow(published),
    setequal(ours$segment, published$segment),
    all(feature_names %in% names(ours)),
    all(feature_names %in% names(published))
  )
  theirs <- published[match(ours$segment, published$segment), ]
  rows <- lapply(feature_names, function(feature) {
    a <- as.numeric(ours[[feature]])
    b <- as.numeric(theirs[[feature]])
    stopifnot(length(a) == length(b), !anyNA(a), !anyNA(b))
    gap <- abs(a - b)
    data.frame(
      feature = feature,
      n_segments = length(a),
      n_different = sum(gap > abs_tol + rel_tol * abs(b)),
      largest_gap = max(gap)
    )
  })
  do.call(rbind, rows)
}

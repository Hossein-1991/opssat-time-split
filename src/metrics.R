# Classification metrics, written out so that each can be checked by hand.

# F1, precision, recall and Matthews correlation from 0/1 vectors.
# A ratio with an empty denominator is 0, the scikit-learn convention.
flag_metrics <- function(truth, flag) {
  stopifnot(length(truth) == length(flag), all(truth %in% c(0, 1)), all(flag %in% c(0, 1)))
  tp <- sum(truth == 1 & flag == 1)
  fp <- sum(truth == 0 & flag == 1)
  fn <- sum(truth == 1 & flag == 0)
  tn <- sum(truth == 0 & flag == 0)
  ratio <- function(top, bottom) if (bottom > 0) top / bottom else 0
  mcc_bottom <- sqrt(as.numeric(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  data.frame(
    f1 = ratio(2 * tp, 2 * tp + fp + fn),
    precision = ratio(tp, tp + fp),
    recall = ratio(tp, tp + fn),
    mcc = ratio(as.numeric(tp) * tn - as.numeric(fp) * fn, mcc_bottom)
  )
}

# Area under the ROC curve: chance that a random anomaly outranks a random
# normal segment, with ties counted as one half.
auc_roc <- function(truth, score) {
  stopifnot(length(truth) == length(score), !anyNA(score))
  n_pos <- sum(truth == 1)
  n_neg <- sum(truth == 0)
  if (n_pos == 0 || n_neg == 0) stop("auc_roc needs both classes")
  (sum(rank(score)[truth == 1]) - n_pos * (n_pos + 1) / 2) / (as.numeric(n_pos) * n_neg)
}

# Average precision: precision at each distinct threshold, weighted by the
# recall gained there.
auc_pr <- function(truth, score) {
  stopifnot(length(truth) == length(score), !anyNA(score))
  if (sum(truth == 1) == 0) stop("auc_pr needs at least one anomaly")
  ord <- order(-score)
  hits <- cumsum(truth[ord])
  last_of_tie <- !duplicated(score[ord], fromLast = TRUE)
  hits <- hits[last_of_tie]
  flagged <- which(last_of_tie)
  sum(diff(c(0, hits)) * hits / flagged) / sum(truth)
}

# Attach the true label, start time and split description to predictions.
label_predictions <- function(predictions, features, splits) {
  test_rows <- splits[splits$is_train == 0, c("split", "design", "kind", "rep", "segment", "future")]
  truth <- features[, c("segment", "channel", "anomaly", "start_s")]
  labelled <- predictions |>
    dplyr::inner_join(test_rows, by = c("split", "segment"), relationship = "many-to-one") |>
    dplyr::inner_join(truth, by = "segment", relationship = "many-to-one")
  stopifnot(nrow(labelled) == nrow(predictions))
  labelled
}

# All metrics per detector x variant x split. Scope "all" uses the whole test
# set; scope "future" only the test segments from the design's future window.
score_predictions <- function(labelled) {
  scored <- function(rows, scope) {
    rows |>
      dplyr::group_by(detector, variant, design, kind, rep, split) |>
      dplyr::summarise(
        scope = scope,
        n = dplyr::n(),
        n_anomalies = sum(anomaly),
        flag_metrics(anomaly, flag),
        auc_pr = auc_pr(anomaly, score),
        auc_roc = auc_roc(anomaly, score),
        .groups = "drop"
      )
  }
  dplyr::bind_rows(
    scored(labelled, "all"),
    scored(labelled[labelled$future == 1, ], "future")
  )
}

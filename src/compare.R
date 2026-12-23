# Compare each time split with its matched random controls.

# The detectors behind every "mean of four" figure. Detectors on raw curves
# are reported on their own, because they get different input.
supervised_detectors <- function() {
  c("logistic", "random_forest", "xgboost", "neural_network")
}

# Per detector: the time split's value, the controls' mean and 95% range.
# A design in which a detector has no controls is left out.
compare_with_controls <- function(scores, metrics = c("f1", "auc_pr", "auc_roc")) {
  long <- scores[scores$design != "published", ] |>
    tidyr::pivot_longer(dplyr::all_of(metrics), names_to = "metric", values_to = "value")
  long |>
    dplyr::group_by(design, variant, scope, metric, detector) |>
    dplyr::filter(any(kind == "control")) |>
    dplyr::summarise(
      n_controls = sum(kind == "control"),
      control_mean = mean(value[kind == "control"]),
      control_low = unname(quantile(value[kind == "control"], 0.025)),
      control_high = unname(quantile(value[kind == "control"], 0.975)),
      time_value = value[kind == "time"],
      gap = control_mean - time_value,
      .groups = "drop"
    )
}

# One-sided permutation p-value. The controls permute time order within each
# channel x class cell, so under "time order does not matter" the time split
# is just one more draw. The smallest possible value is 1 / (n_controls + 1).
permutation_p <- function(observed, permuted) {
  stopifnot(length(observed) == 1, length(permuted) > 0, !anyNA(permuted))
  (1 + sum(permuted <= observed)) / (1 + length(permuted))
}

# One test per design x variant x metric, on the mean over the supervised
# detectors. A single test avoids a multiple-comparison correction across them.
test_time_effect <- function(scores, metrics = c("f1", "auc_pr", "auc_roc")) {
  scores[scores$design != "published" & scores$scope == "all" &
           scores$detector %in% supervised_detectors(), ] |>
    tidyr::pivot_longer(dplyr::all_of(metrics), names_to = "metric", values_to = "value") |>
    dplyr::group_by(design, variant, metric, kind, rep) |>
    dplyr::summarise(value = mean(value), .groups = "drop") |>
    dplyr::group_by(design, variant, metric) |>
    dplyr::summarise(
      time_value = value[kind == "time"],
      control_mean = mean(value[kind == "control"]),
      gap = control_mean - time_value,
      n_controls = sum(kind == "control"),
      p_value = permutation_p(value[kind == "time"], value[kind == "control"]),
      .groups = "drop"
    )
}

# 95% interval for F1 on the original split of each design. Neighbouring
# segments are not independent, so whole blocks of time are resampled.
bootstrap_f1 <- function(labelled, block_minutes, n_boot, seed) {
  counts <- labelled[labelled$kind != "control", ] |>
    dplyr::mutate(block = floor(start_s / (60 * block_minutes))) |>
    dplyr::group_by(design, variant, detector, block) |>
    dplyr::summarise(
      tp = sum(anomaly == 1 & flag == 1),
      wrong = sum(anomaly != flag),
      .groups = "drop"
    )
  one_group <- function(rows, key) {
    n_blocks <- nrow(rows)
    f1 <- withr_seed(seed, replicate(n_boot, {
      pick <- sample.int(n_blocks, replace = TRUE)
      tp <- sum(rows$tp[pick])
      bottom <- 2 * tp + sum(rows$wrong[pick])
      if (bottom > 0) 2 * tp / bottom else 0
    }))
    data.frame(
      n_blocks = n_blocks,
      f1 = 2 * sum(rows$tp) / (2 * sum(rows$tp) + sum(rows$wrong)),
      f1_low = unname(quantile(f1, 0.025)),
      f1_high = unname(quantile(f1, 0.975))
    )
  }
  counts |>
    dplyr::group_by(design, variant, detector) |>
    dplyr::group_modify(one_group) |>
    dplyr::ungroup()
}

# Evaluate `code` under a fixed seed, then restore the caller's random state.
withr_seed <- function(seed, code) {
  had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old_seed <- if (had_seed) get(".Random.seed", envir = globalenv()) else NULL
  on.exit(
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = globalenv())
    } else {
      rm(".Random.seed", envir = globalenv())
    }
  )
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  force(code)
}

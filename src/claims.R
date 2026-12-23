# The report's conclusions as testable statements. The node that calls this
# stops the build if a rerun no longer supports the text of the report.

check_claims <- function(time_test, comparison, proximity, feature_audit) {
  pick <- function(design, variant, metric, column) {
    value <- time_test[[column]][time_test$design == design & time_test$variant == variant &
                                   time_test$metric == metric]
    stopifnot(length(value) == 1)
    value
  }
  near <- function(kind) proximity$share[proximity$design == "chronological" & proximity$kind == kind]
  supervised_gaps <- comparison$gap[
    comparison$design == "months_ahead" & comparison$metric == "auc_pr" &
      comparison$detector %in% c("logistic", "random_forest", "xgboost", "neural_network")
  ]
  gap_of <- function(detector, variants = c("as_sampled", "harmonised")) {
    gap <- comparison$gap[comparison$design == "months_ahead" & comparison$metric == "auc_pr" &
                            comparison$scope == "all" & comparison$detector == detector &
                            comparison$variant %in% variants]
    stopifnot(length(gap) == length(variants))
    gap
  }
  ahead <- comparison[comparison$design == "months_ahead" & comparison$metric == "auc_pr" &
                        comparison$scope == "all" & comparison$variant == "as_sampled", ]
  value_of <- function(detector) {
    value <- ahead$time_value[ahead$detector == detector]
    stopifnot(length(value) == 1)
    value
  }
  claims <- list(
    "Months ahead, supervised detectors do worse than matched controls (F1, p <= 0.05)" =
      pick("months_ahead", "as_sampled", "f1", "gap") > 0.05 &&
      pick("months_ahead", "as_sampled", "f1", "p_value") <= 0.05,
    "The same holds for the threshold-free AUC-PR" =
      pick("months_ahead", "as_sampled", "auc_pr", "gap") > 0.05 &&
      pick("months_ahead", "as_sampled", "auc_pr", "p_value") <= 0.05,
    "Every supervised detector on features loses AUC-PR, on the full test set and on June alone" =
      length(supervised_gaps) == 16 && all(supervised_gaps > 0),
    "Equal sampling shrinks the gap but does not close it" =
      pick("months_ahead", "harmonised", "auc_pr", "gap") <
      pick("months_ahead", "as_sampled", "auc_pr", "gap") &&
      pick("months_ahead", "harmonised", "f1", "gap") <
      pick("months_ahead", "as_sampled", "f1", "gap") &&
      pick("months_ahead", "harmonised", "auc_pr", "p_value") <= 0.05,
    "Months ahead, the convolutional network on curves loses less AUC-PR than every detector on features" =
      max(gap_of("raw_cnn")) <= 0.05 && max(gap_of("raw_cnn")) < min(supervised_gaps),
    "Months ahead, the GRU has the best AUC-PR of all detectors in the pipeline" =
      value_of("gru") == max(ahead$time_value) && sum(ahead$time_value == max(ahead$time_value)) == 1,
    "Months ahead, the GRU loses at most 0.05 AUC-PR against its matched controls" =
      gap_of("gru", "as_sampled") <= 0.05,
    "Months ahead, a straight line beats every trained detector on the published features" =
      value_of("straight_line") >
      max(vapply(c("logistic", "random_forest", "xgboost", "neural_network"), value_of, numeric(1))),
    "Normalising each segment first removes most of XGBoost's loss (telemetry as sampled)" =
      gap_of("xgboost_normalised", "as_sampled") < 0.5 * gap_of("xgboost", "as_sampled"),
    "Hours ahead, the average gap is at most 0.03" =
      abs(pick("chronological", "as_sampled", "f1", "gap")) <= 0.03 &&
      abs(pick("chronological", "as_sampled", "auc_pr", "gap")) <= 0.03,
    "Hours ahead, few test segments have a close training neighbour; in controls most do" =
      near("time") < 0.05 && near("control") > 0.5,
    "At least 16 of 18 features match the published file in every segment" =
      sum(feature_audit$n_different == 0) >= 16
  )
  result <- data.frame(claim = names(claims), holds = unlist(claims), row.names = NULL)
  if (!all(result$holds)) {
    stop("claims no longer supported: ", paste(result$claim[!result$holds], collapse = "; "))
  }
  result
}

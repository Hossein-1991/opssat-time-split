# Copies every score of the finished pipeline into results/ and draws all random twins.
# Run by hand from the root, after the pipeline was built there:
#   nix develop --command Rscript docs/make_results.R [folder with _pipeline/]
library(ggplot2)
source("src/plots.R")

folder <- c(commandArgs(trailingOnly = TRUE), ".")[1]
logs <- sort(list.files(file.path(folder, "_pipeline"), "^build_log_.*[.]json$", full.names = TRUE))
stopifnot("Build the pipeline first" = length(logs) > 0)
built <- jsonlite::fromJSON(logs[length(logs)])$out_path
scores <- as.data.frame(arrow::read_ipc_file(file.path(built, "scores", "artifact")))
scores <- scores[scores$scope == "all", ]

models <- c(gru = "GRU", raw_cnn = "CNN", xgboost_normalised = "XGBoost, normalised",
            straight_line = "Straight line", random_forest = "Random forest", xgboost = "XGBoost",
            neural_network = "Neural network", logistic = "Logistic regression", isolation_forest = "Isolation forest")
versions <- c(as_sampled = "original", harmonised = "thinned")
designs <- c(months_ahead = "months ahead", chronological = "hours ahead")
scores$model <- factor(models[scores$detector], levels = models)
scores$readings <- factor(versions[scores$variant], levels = versions)

# One row per model, readings and time split; one column per twin -----------------------
twin_table <- function(metric) {
  cells <- scores[scores$design %in% names(designs), ]
  cells$split_name <- factor(designs[cells$design], levels = designs)
  cells$column <- ifelse(cells$kind == "time", "time_split", sprintf("twin_%02d", cells$rep))
  wide <- tidyr::pivot_wider(cells[c("split_name", "readings", "model", "column", metric)],
                             names_from = "column", values_from = dplyr::all_of(metric))
  twins <- sprintf("twin_%02d", 1:99)
  numbers <- as.matrix(wide[twins])
  wide$twins <- rowSums(!is.na(numbers))
  wide$twins_mean <- rowMeans(numbers, na.rm = TRUE)
  # The GRU has no twins for hours ahead, so its cells stay empty.
  wide$twins_lowest <- apply(numbers, 1, function(x) if (all(is.na(x))) NA else min(x, na.rm = TRUE))
  wide$twins_highest <- apply(numbers, 1, function(x) if (all(is.na(x))) NA else max(x, na.rm = TRUE))
  wide <- wide[order(wide$split_name, wide$readings, wide$model),
               c("split_name", "readings", "model", "time_split", "twins", "twins_mean", "twins_lowest", "twins_highest", twins)]
  wide$twins_mean[is.nan(wide$twins_mean)] <- NA
  names(wide)[1] <- "split"
  dplyr::mutate(wide, dplyr::across(where(is.double), \(x) round(x, 3)))
}
write.csv(twin_table("auc_pr"), "results/twins_auc_pr.csv", row.names = FALSE, na = "")
write.csv(twin_table("f1"), "results/twins_f1.csv", row.names = FALSE, na = "")

# The three real splits, with every metric ---------------------------------------------
real <- scores[scores$kind != "control", ]
real$split <- factor(c(designs, published = "published")[real$design], levels = c("published", "months ahead", "hours ahead"))
real$found <- round(real$recall * real$n_anomalies)
real$missed <- real$n_anomalies - real$found
real$false_alarms <- ifelse(real$found == 0, NA, round(real$found / real$precision - real$found))
real <- real[order(real$split, real$readings, real$model),
             c("split", "readings", "model", "n", "n_anomalies", "found", "missed", "false_alarms",
               "auc_pr", "auc_roc", "f1", "precision", "recall", "mcc")]
names(real)[4:5] <- c("test_segments", "anomalies")
write.csv(dplyr::mutate(real, dplyr::across(auc_pr:mcc, \(x) round(x, 3))), "results/real_splits.csv", row.names = FALSE, na = "")

# Every twin as one dot -----------------------------------------------------------------
june <- scores[scores$design == "months_ahead", ]
june$panel <- factor(ifelse(june$variant == "as_sampled", "Original readings", "Thinned readings"))
june$model <- factor(june$model, levels = rev(models))
keys <- c("One random twin" = "#257de0", "Months ahead (June)" = "#f47230")
figure <- ggplot(june, aes(auc_pr, model)) +
  geom_point(data = june[june$kind == "control", ], aes(colour = names(keys)[1]), size = 1.1, alpha = 0.45,
             position = position_jitter(width = 0, height = 0.22, seed = 1)) +
  geom_point(data = june[june$kind == "time", ], aes(colour = names(keys)[2]), size = 4, shape = 18) +
  facet_wrap(~panel) +
  scale_colour_manual(name = NULL, values = keys, breaks = names(keys),
                      guide = guide_legend(override.aes = list(size = c(2, 4), shape = c(16, 18), alpha = 1))) +
  scale_x_continuous(limits = c(0.2, 1), breaks = seq(0.2, 1, 0.2)) +
  labs(x = "AUC-PR (higher is better)", y = NULL) + report_theme() +
  theme(axis.text.y = element_text(colour = "#191919"))
ggsave("docs/images/twins.png", figure, width = 10, height = 4.6, dpi = 170, bg = "white")

# Charts for the report. Each function takes data and returns a ggplot.

detector_labels <- function() {
  c(logistic = "Logistic regression", random_forest = "Random forest",
    xgboost = "XGBoost", neural_network = "Neural network",
    xgboost_normalised = "XGBoost, normalised", raw_cnn = "CNN on curves", gru = "GRU on curves",
    straight_line = "Straight line (no training)", isolation_forest = "Isolation forest (no labels)")
}

design_labels <- function() {
  c(published = "Published split", chronological = "Hours ahead", months_ahead = "Months ahead")
}

variant_labels <- function() {
  c(as_sampled = "As sampled", harmonised = "Thinned to 5 s")
}

report_theme <- function() {
  ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(
      text = ggplot2::element_text(colour = "#191919"),
      axis.text = ggplot2::element_text(colour = "#666666"),
      axis.title = ggplot2::element_text(colour = "#666666", size = 11),
      strip.text = ggplot2::element_text(colour = "#191919", face = "bold", hjust = 0),
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major = ggplot2::element_line(colour = "#ececec", linewidth = 0.3),
      panel.grid.major.y = ggplot2::element_blank(),
      panel.spacing = ggplot2::unit(1.4, "lines"),
      legend.position = "top",
      legend.justification = "left",
      legend.title = ggplot2::element_blank(),
      plot.background = ggplot2::element_rect(fill = "white", colour = NA)
    )
}

# When was each segment recorded, and was it an anomaly?
plot_timeline <- function(features, cutoff) {
  data <- features |>
    dplyr::mutate(
      time = as.POSIXct(start_s, origin = "1970-01-01", tz = "UTC"),
      campaign = factor(ifelse(time < as.POSIXct(cutoff, tz = "UTC"), "January and February 2022", "1-2 June 2022"),
                        levels = c("January and February 2022", "1-2 June 2022")),
      class = ifelse(anomaly == 1, "Anomaly", "Normal"),
      channel = factor(channel, levels = rev(sort(unique(channel))))
    ) |>
    dplyr::arrange(anomaly)
  ggplot2::ggplot(data, ggplot2::aes(time, channel, colour = class)) +
    ggplot2::geom_point(shape = 124, size = 4) +
    ggplot2::facet_wrap(~campaign, scales = "free_x") +
    ggplot2::scale_colour_manual(values = c(Normal = "#257de0", Anomaly = "#f47230"),
                                 breaks = c("Normal", "Anomaly")) +
    ggplot2::scale_x_datetime(date_labels = "%d %b\n%H:%M", timezone = "UTC", breaks = scales::breaks_pretty(4)) +
    ggplot2::labs(x = "Start of segment (UTC)", y = NULL) +
    ggplot2::guides(colour = ggplot2::guide_legend(override.aes = list(size = 5))) +
    report_theme()
}

# Time split against the 95% range of its matched controls.
plot_comparison <- function(comparison, metric, axis_title) {
  data <- comparison[comparison$metric == metric & comparison$scope == "all", ] |>
    dplyr::mutate(
      detector = factor(detector_labels()[detector], levels = rev(detector_labels())),
      design = factor(design_labels()[design], levels = design_labels()),
      variant = factor(variant_labels()[variant], levels = variant_labels())
    )
  colours <- c("Matched random controls (mean, 95% range)" = "#257de0", "Trained on the past only" = "#f47230")
  ggplot2::ggplot(data, ggplot2::aes(y = detector)) +
    ggplot2::geom_linerange(
      ggplot2::aes(xmin = control_low, xmax = control_high, colour = names(colours)[1]), linewidth = 1
    ) +
    ggplot2::geom_point(ggplot2::aes(x = control_mean, colour = names(colours)[1], shape = names(colours)[1]), size = 2) +
    ggplot2::geom_point(ggplot2::aes(x = time_value, colour = names(colours)[2], shape = names(colours)[2]), size = 3) +
    ggplot2::facet_grid(variant ~ design) +
    ggplot2::scale_colour_manual(name = NULL, values = colours, breaks = names(colours)) +
    ggplot2::scale_shape_manual(name = NULL, values = stats::setNames(c(16, 18), names(colours)), breaks = names(colours)) +
    ggplot2::scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), labels = c("0", "0.25", "0.5", "0.75", "1")) +
    ggplot2::labs(x = axis_title, y = NULL) +
    report_theme()
}

# How far does each feature move between campaigns, before and after thinning?
plot_drift <- function(drift) {
  data <- drift |>
    dplyr::group_by(feature, variant) |>
    dplyr::summarise(ks = median(ks), .groups = "drop") |>
    tidyr::pivot_wider(names_from = variant, values_from = ks) |>
    dplyr::arrange(as_sampled, harmonised)
  data$feature <- factor(data$feature, levels = data$feature)
  colours <- c("As sampled" = "#f47230", "Thinned to 5 s" = "#257de0")
  ggplot2::ggplot(data, ggplot2::aes(y = feature)) +
    ggplot2::geom_segment(ggplot2::aes(x = harmonised, xend = as_sampled, yend = feature),
                          colour = "#cfcfcf", linewidth = 0.8) +
    ggplot2::geom_point(ggplot2::aes(x = as_sampled, colour = "As sampled", shape = "As sampled"), size = 3.2) +
    ggplot2::geom_point(ggplot2::aes(x = harmonised, colour = "Thinned to 5 s", shape = "Thinned to 5 s"), size = 2.6) +
    ggplot2::scale_colour_manual(name = NULL, values = colours, breaks = names(colours)) +
    ggplot2::scale_shape_manual(name = NULL, values = c("As sampled" = 18, "Thinned to 5 s" = 16), breaks = names(colours)) +
    ggplot2::scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), labels = c("0", "0.25", "0.5", "0.75", "1")) +
    ggplot2::labs(x = "Drift from January/February to June (KS distance, median over channels)", y = NULL) +
    report_theme()
}

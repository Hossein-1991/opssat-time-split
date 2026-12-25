# Draws the four README figures from the raw data. Run by hand from the root:
#   nix develop --command Rscript docs/make_figures.R
library(ggplot2)
source("src/plots.R")

telemetry <- read.csv("data/segments.csv")
published <- read.csv("data/dataset.csv")

# Figure 1: real segments, normal and anomalous, from both kinds of sensor ----------
examples <- data.frame(
  segment = c(122, 104, 24, 288, 1665, 1080, 1718, 819),
  title = c("Normal: one smooth wave", "Anomaly: drops to zero",
            "Anomaly: a minute at zero", "Anomaly: sudden spike",
            "Normal: one smooth hill", "Anomaly: short dip",
            "Anomaly: falls to zero twice", "Anomaly: three bumps")
)
examples$panel <- factor(sprintf("%s\nSegment %d", examples$title, examples$segment),
                         levels = sprintf("%s\nSegment %d", examples$title, examples$segment))
signals <- merge(telemetry, examples, by = "segment")
signals <- signals[order(signals$segment, signals$timestamp), ]
time <- as.numeric(as.POSIXct(signals$timestamp, format = "%Y-%m-%dT%H:%M:%OS", tz = "UTC"))
signals$second <- time - ave(time, signals$segment, FUN = min)
draw_row <- function(segments, sensor) {
  ggplot(signals[signals$segment %in% segments, ], aes(second, value, colour = factor(anomaly))) +
    geom_line(linewidth = 0.8) +
    facet_wrap(~panel, nrow = 1, scales = "free") +
    scale_colour_manual(values = c("0" = "#257de0", "1" = "#f47230"), guide = "none") +
    labs(x = "Seconds since the start of the segment", y = NULL, title = sensor) +
    report_theme() +
    theme(axis.text.y = element_blank(), plot.title = element_text(size = 13, face = "bold"),
          strip.text = element_text(size = 10.5))
}
figure_1 <- patchwork::wrap_plots(
  draw_row(c(122, 104, 24, 288), "Magnetometer (magnetic field)"),
  draw_row(c(1665, 1080, 1718, 819), "Photodiode (light)"), ncol = 1
)
ggsave("docs/images/segments.png", figure_1, width = 11, height = 6, dpi = 170, bg = "white")

# Figure 3: what the detectors receive for one segment ------------------------------
one <- signals[signals$segment == 104, ]
row <- published[published$segment == 104, ]
left <- ggplot(one, aes(second, value)) +
  geom_point(size = 0.9, colour = "#f47230") +
  labs(x = "Seconds", y = NULL, title = sprintf("Raw segment: %d readings", nrow(one))) +
  report_theme() + theme(axis.text.y = element_blank())
shown <- c("mean", "var", "len", "duration", "n_peaks", "diff_peaks", "kurtosis", "skew")
numbers <- data.frame(y = rev(seq_along(shown)), name = shown,
                      value = vapply(shown, function(f) format(signif(row[[f]], 3)), ""))
middle <- ggplot(numbers) +
  geom_text(aes(0, y, label = name), hjust = 0, size = 4, colour = "#191919") +
  geom_text(aes(1, y, label = value), hjust = 1, size = 4, colour = "#191919") +
  annotate("text", x = 0, y = 0, label = "... and 10 more", hjust = 0, size = 4, colour = "#666666") +
  xlim(-0.05, 1.05) + ylim(-0.6, length(shown) + 0.4) +
  labs(title = "Form 1: 18 features") + theme_void(base_size = 12) +
  theme(plot.title = element_text(colour = "#191919", size = 14))
moments <- seq(min(one$second), max(one$second), length.out = 256)
spread <- sqrt(mean((one$value - mean(one$value))^2))
curve <- data.frame(point = 1:256, value = (approx(one$second, one$value, moments)$y - mean(one$value)) / spread)
right <- ggplot(curve, aes(point, value)) +
  geom_line(linewidth = 0.8, colour = "#f47230") +
  labs(x = "Point", y = NULL, title = "Form 2: 256 normalised points") + report_theme()
figure_3 <- patchwork::wrap_plots(left, middle, right, nrow = 1, widths = c(1, 0.75, 1))
ggsave("docs/images/forms.png", figure_3, width = 11, height = 3.3, dpi = 170, bg = "white")

# Figure 4: readings against points, for the shortest and the longest segment ---------
draw_resizing <- function(id) {
  rows <- telemetry[telemetry$segment == id, ]
  rows <- rows[order(rows$timestamp), ]
  time <- as.numeric(as.POSIXct(rows$timestamp, format = "%Y-%m-%dT%H:%M:%OS", tz = "UTC"))
  time <- time - min(time)
  moments <- seq(0, max(time), length.out = 256)
  draw <- function(x, y, title, colour, size) {
    ggplot(data.frame(x, y), aes(x, y)) + geom_point(colour = colour, size = size) +
      labs(x = "Seconds", y = NULL, title = title) + ylim(range(rows$value)) +
      report_theme() + theme(axis.text.y = element_blank(), plot.title = element_text(size = 13))
  }
  list(
    draw(time, rows$value, sprintf("Segment %d: %s readings", id, format(nrow(rows), big.mark = ",")),
         "#f47230", if (nrow(rows) < 50) 3 else 0.6),
    draw(moments, approx(time, rows$value, moments)$y, sprintf("Segment %d: 256 points", id), "#257de0", 0.6)
  )
}
figure_4 <- patchwork::wrap_plots(c(draw_resizing(1069), draw_resizing(322)), ncol = 2)
ggsave("docs/images/points.png", figure_4, width = 10, height = 5.4, dpi = 170, bg = "white")

# Figure 2: which segments each split trains on ------------------------------------
start <- tapply(telemetry$timestamp, telemetry$segment, min)
table <- published[order(start[as.character(published$segment)], published$segment), ]
n <- nrow(table)
n_early <- sum(start < "2022-03-01")
rank <- seq_len(n)

# Same rule as matched_random_split() in src/splits.py, for one example control.
matched <- function(reference) {
  cell <- paste(table$channel, table$anomaly)
  chosen <- lapply(split(rank, cell), function(rows) rows[sample.int(length(rows), sum(reference[rows]))])
  rank %in% unlist(chosen)
}
set.seed(1)
months <- rank <= n_early
hours <- rank <= sum(table$train)
splits <- list(
  "Published random split" = table$train == 1,
  "Time split: months ahead" = months,
  "   one of its 99 random twins" = matched(months),
  "Time split: hours ahead" = hours,
  "   one of its 99 random twins " = matched(hours)
)
long <- do.call(rbind, lapply(names(splits), function(name) {
  data.frame(split = name, rank = rank, role = ifelse(splits[[name]], "Training", "Test"))
}))
long$split <- factor(long$split, levels = rev(names(splits)))
figure_2 <- ggplot(long, aes(rank, split, fill = role)) +
  geom_tile(height = 0.62) +
  geom_vline(xintercept = n_early + 0.5, colour = "#191919", linewidth = 0.5, linetype = "dashed") +
  scale_fill_manual(values = c(Training = "#257de0", Test = "#f47230"), breaks = c("Training", "Test")) +
  scale_x_continuous(breaks = c(n_early / 2, (n_early + n) / 2),
                     labels = c("January and February 2022", "1-2 June 2022"), expand = c(0, 0)) +
  labs(x = sprintf("All %s segments, oldest on the left", format(n, big.mark = ",")), y = NULL) +
  report_theme() +
  theme(panel.grid = element_blank(), axis.text.y = element_text(hjust = 0, colour = "#191919"))
ggsave("docs/images/splits.png", figure_2, width = 10, height = 3.3, dpi = 170, bg = "white")

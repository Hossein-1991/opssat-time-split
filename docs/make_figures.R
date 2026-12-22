# Draws the two README figures from the raw data. Run by hand from the root:
#   nix develop --command Rscript docs/make_figures.R
library(ggplot2)
source("src/plots.R")

telemetry <- read.csv("data/segments.csv")
published <- read.csv("data/dataset.csv")

# Figure 1: four real segments from one magnetometer channel ---------------------
examples <- c("85" = "Segment 85: normal", "118" = "Segment 118: normal",
              "214" = "Segment 214: anomaly", "141" = "Segment 141: anomaly")
signals <- telemetry[telemetry$segment %in% names(examples), ]
signals$second <- ave(seq_len(nrow(signals)), signals$segment, FUN = seq_along) - 1
signals$title <- factor(examples[as.character(signals$segment)], levels = examples)
figure_1 <- ggplot(signals, aes(second, value * 1e5, colour = factor(anomaly))) +
  geom_line(linewidth = 0.7) +
  facet_wrap(~title, nrow = 1, scales = "free") +
  scale_colour_manual(values = c("0" = "#257de0", "1" = "#f47230"), guide = "none") +
  labs(x = "Seconds since the start of the segment", y = "CADC0872 (x 0.00001)") +
  report_theme()
ggsave("docs/images/segments.png", figure_1, width = 10, height = 2.7, dpi = 170, bg = "white")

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
  "   one of its 99 matched controls" = matched(months),
  "Time split: hours ahead" = hours,
  "   one of its 99 matched controls " = matched(hours)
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

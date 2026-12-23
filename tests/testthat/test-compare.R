source("../../src/compare.R")
library(testthat)

toy_scores <- function(time_value, control_values) {
  grid <- expand.grid(rep = 0:length(control_values), detector = supervised_detectors(),
                      stringsAsFactors = FALSE)
  values <- c(time_value, control_values)[grid$rep + 1]
  data.frame(grid, design = "months_ahead", variant = "as_sampled", scope = "all",
             kind = ifelse(grid$rep == 0, "time", "control"),
             f1 = values, auc_pr = values, auc_roc = values)
}

test_that("permutation p-value matches hand counts", {
  expect_equal(permutation_p(0.5, c(0.6, 0.7, 0.8)), 1 / 4)
  expect_equal(permutation_p(0.65, c(0.6, 0.7, 0.8)), 2 / 4)
  expect_equal(permutation_p(0.9, c(0.6, 0.7, 0.8)), 1)
})

test_that("gap is control mean minus time split", {
  result <- compare_with_controls(toy_scores(0.5, c(0.7, 0.8, 0.9)))
  expect_equal(nrow(result), 3 * length(supervised_detectors()))
  expect_equal(result$gap, rep(0.3, nrow(result)))
  expect_equal(result$control_mean, rep(0.8, nrow(result)))
})

test_that("a design without controls is left out, not reported as NA", {
  scores <- toy_scores(0.5, c(0.7, 0.9))
  lone <- transform(scores[scores$kind == "time", ], design = "chronological")
  result <- compare_with_controls(rbind(scores, lone))
  expect_equal(unique(result$design), "months_ahead")
  expect_false(anyNA(result))
})

test_that("the test for a time effect uses all controls", {
  result <- test_time_effect(toy_scores(0.5, seq(0.6, 0.9, length.out = 19)))
  expect_equal(result$p_value, rep(1 / 20, 3))
  expect_equal(result$n_controls, rep(19L, 3))
})

toy_labelled <- function(flag) {
  data.frame(kind = "time", design = "d", variant = "v", detector = "x",
             start_s = seq(0, by = 600, length.out = 12),
             anomaly = rep(c(0, 1), 6), flag = flag)
}

test_that("bootstrap: perfect flags give F1 = 1 with no spread", {
  result <- bootstrap_f1(toy_labelled(rep(c(0, 1), 6)), block_minutes = 30, n_boot = 50, seed = 1)
  expect_equal(c(result$f1, result$f1_low, result$f1_high), c(1, 1, 1))
  expect_equal(result$n_blocks, 4)
})

test_that("bootstrap: interval contains the estimate, repeats, leaves the seed alone", {
  flags <- c(0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0)
  set.seed(42)
  before <- .Random.seed
  first <- bootstrap_f1(toy_labelled(flags), 30, 200, seed = 7)
  expect_identical(.Random.seed, before)
  expect_equal(bootstrap_f1(toy_labelled(flags), 30, 200, seed = 7), first)
  # tp = 4, wrong = 4: F1 = 8 / 12
  expect_equal(first$f1, 8 / 12)
  expect_lte(first$f1_low, first$f1)
  expect_gte(first$f1_high, first$f1)
})

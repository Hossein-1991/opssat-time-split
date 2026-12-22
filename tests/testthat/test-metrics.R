source("../../src/metrics.R")
library(testthat)

test_that("flag metrics match a hand calculation", {
  # tp = 3, fn = 1, fp = 2, tn = 4
  truth <- c(1, 1, 1, 1, 0, 0, 0, 0, 0, 0)
  flag <- c(1, 1, 1, 0, 1, 1, 0, 0, 0, 0)
  result <- flag_metrics(truth, flag)
  expect_equal(result$precision, 3 / 5)
  expect_equal(result$recall, 3 / 4)
  expect_equal(result$f1, 6 / 9)
  expect_equal(result$mcc, (3 * 4 - 2 * 1) / sqrt(5 * 4 * 6 * 5))
})

test_that("ranking metrics match a hand calculation", {
  # Ranked: anomaly, normal, anomaly, normal. AP = 1/2 * 1 + 1/2 * 2/3.
  # AUC: 3 of the 4 anomaly-normal pairs are in the right order.
  truth <- c(1, 0, 1, 0)
  score <- c(0.9, 0.8, 0.7, 0.1)
  expect_equal(auc_pr(truth, score), 1 / 2 + 1 / 3)
  expect_equal(auc_roc(truth, score), 3 / 4)
})

test_that("all metrics agree with the scikit-learn reference, ties included", {
  cases <- read.csv("../fixtures/metric_cases.csv")
  reference <- read.csv("../fixtures/reference_metrics.csv")
  for (id in reference$case) {
    rows <- cases[cases$case == id, ]
    ours <- cbind(flag_metrics(rows$truth, rows$flag),
                  auc_pr = auc_pr(rows$truth, rows$score),
                  auc_roc = auc_roc(rows$truth, rows$score))
    expect_equal(unlist(ours), unlist(reference[reference$case == id, names(ours)]),
                 tolerance = 1e-10)
  }
})

test_that("uninformative and perfect scores give the textbook values", {
  truth <- rep(c(0, 1), c(30, 10))
  expect_equal(auc_roc(truth, rep(1, 40)), 0.5)
  expect_equal(auc_pr(truth, rep(1, 40)), 0.25)
  expect_equal(auc_roc(truth, truth), 1)
  expect_equal(auc_pr(truth, truth), 1)
})

test_that("ranking metrics ignore any increasing rescaling of the score", {
  truth <- c(0, 1, 0, 1, 1, 0, 0)
  score <- c(0.1, 0.4, 0.35, 0.8, 0.3, 0.2, 0.6)
  expect_equal(auc_roc(truth, exp(5 * score)), auc_roc(truth, score))
  expect_equal(auc_pr(truth, exp(5 * score)), auc_pr(truth, score))
})

test_that("bad input fails loudly", {
  expect_error(flag_metrics(c(0, 1), 1))
  expect_error(flag_metrics(c(0, 2), c(0, 1)))
  expect_error(auc_roc(c(1, 1), c(0.2, 0.3)), "both classes")
  expect_error(auc_pr(c(0, 1), c(NA, 1)))
})

test_that("no prediction is lost or duplicated when labels are attached", {
  features <- data.frame(segment = 1:3, channel = "A", anomaly = c(0, 1, 0), start_s = 1:3)
  splits <- data.frame(split = "s", design = "d", kind = "time", rep = 0, segment = 1:3,
                       is_train = c(1, 0, 0), future = c(0, 1, 1))
  predictions <- data.frame(split = "s", segment = 2:3, score = c(0.9, 0.1), flag = c(1, 0))
  expect_equal(label_predictions(predictions, features, splits)$anomaly, c(1, 0))
  stray <- rbind(predictions, data.frame(split = "s", segment = 1, score = 0, flag = 0))
  expect_error(label_predictions(stray, features, splits))
})

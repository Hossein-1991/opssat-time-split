source("../../src/context.R")
source("../../src/audit.R")
library(testthat)

test_that("nearest training gap matches a hand-drawn timeline", {
  #        train     test      train     test
  start <- c(0,       12,       30,       100)
  end   <- c(10,      20,       40,       110)
  train <- c(1,       0,        1,        0)
  # Test 1: 2 s after a training segment, 10 s before the next one.
  # Test 2: 60 s after the last one.
  expect_equal(nearest_train_gap(start, end, train), c(2, 60))
})

test_that("a channel without training data has no neighbour", {
  expect_equal(nearest_train_gap(1:2, 2:3, c(0, 0)), c(Inf, Inf))
})

test_that("fast gap search agrees with brute force", {
  set.seed(3)
  start <- cumsum(runif(60, 11, 50))
  end <- start + 10
  train <- rbinom(60, 1, 0.5)
  brute <- vapply(which(train == 0), function(i) {
    j <- which(train == 1)
    min(pmax(start[i] - end[j], start[j] - end[i]))
  }, numeric(1))
  expect_equal(nearest_train_gap(start, end, train), brute)
})

test_that("KS distance: known values and agreement with stats::ks.test", {
  expect_equal(ks_distance(1:4, 1:4), 0)
  expect_equal(ks_distance(1:4, 5:8), 1)
  set.seed(1)
  a <- rnorm(40)
  b <- rnorm(30, 1)
  expect_equal(ks_distance(a, b), unname(ks.test(a, b)$statistic))
})

test_that("audit counts real differences and accepts rounding noise", {
  ours <- data.frame(segment = 1:3, x = c(1, 2, 3), y = c(1, 2, 3))
  theirs <- data.frame(segment = 3:1, x = c(3, 2, 1) * (1 + 1e-12), y = c(3, 2.5, 1))
  result <- audit_features(ours, theirs, c("x", "y"))
  expect_equal(result$n_different, c(0L, 1L))
  expect_error(audit_features(ours[1:2, ], theirs, "x"))
})

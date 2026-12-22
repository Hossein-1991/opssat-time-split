source("../../src/claims.R")
library(testthat)

# Inputs that support every conclusion. Each test then breaks one of them.
supporting <- function() {
  time_test <- expand.grid(design = c("months_ahead", "chronological"),
                           variant = c("as_sampled", "harmonised"),
                           metric = c("f1", "auc_pr"), stringsAsFactors = FALSE)
  time_test$gap <- ifelse(time_test$design == "chronological", 0.01,
                          ifelse(time_test$variant == "as_sampled", 0.2, 0.1))
  time_test$p_value <- ifelse(time_test$design == "chronological", 0.4, 0.01)
  comparison <- expand.grid(
    design = "months_ahead", metric = "auc_pr", scope = c("all", "future"),
    variant = c("as_sampled", "harmonised"),
    detector = c("logistic", "random_forest", "xgboost", "neural_network", "raw_cnn", "xgboost_normalised", "isolation_forest"),
    stringsAsFactors = FALSE
  )
  comparison$gap <- ifelse(comparison$detector %in% c("raw_cnn", "xgboost_normalised"), 0.02, 0.1)
  list(
    time_test = time_test,
    comparison = comparison,
    proximity = data.frame(design = "chronological", kind = c("time", "control"), share = c(0.01, 0.9)),
    feature_audit = data.frame(n_different = c(rep(0, 16), 6, 6))
  )
}

test_that("supported conclusions pass", {
  expect_true(all(do.call(check_claims, supporting())$holds))
})

test_that("the build stops when the months-ahead effect disappears", {
  input <- supporting()
  input$time_test$p_value <- 0.4
  expect_error(do.call(check_claims, input), "no longer supported")
})

test_that("the build stops when a single detector contradicts the text", {
  input <- supporting()
  input$comparison$gap[1] <- -0.01
  expect_error(do.call(check_claims, input), "Every supervised detector")
})

test_that("the build stops when the raw-curve network loses as much as the others", {
  input <- supporting()
  input$comparison$gap[input$comparison$detector == "raw_cnn"] <- 0.2
  expect_error(do.call(check_claims, input), "network on raw curves")
})

test_that("the build stops when normalising no longer helps", {
  input <- supporting()
  input$comparison$gap[input$comparison$detector == "xgboost_normalised"] <- 0.09
  expect_error(do.call(check_claims, input), "Normalising each segment")
})

test_that("the build stops when thinning no longer shrinks the gap", {
  input <- supporting()
  input$time_test$gap[input$time_test$variant == "harmonised"] <- 0.25
  expect_error(do.call(check_claims, input), "Equal sampling")
})

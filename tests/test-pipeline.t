-- Structure and data contracts of the pipeline.
-- Importing the pipeline builds it; unchanged nodes come from the cache.
import "src/pipeline.t"

-- Structure: catches a refactoring that breaks the graph -----------------------
assert(expect_pipeline(p))
assert(expect_nodes(p, [
  "segments", "published_features", "gpu_results", "features", "features_5s", "curves", "curves_5s",
  "feature_audit", "splits",
  "pred_logistic", "pred_forest", "pred_xgboost", "pred_network", "pred_isolation",
  "normalised", "normalised_5s", "pred_normalised", "pred_raw", "pred_raw_5s",
  "pred_line", "pred_gru", "pred_gru_controls", "models",
  "scores", "comparison", "time_test", "f1_intervals",
  "proximity", "campaigns", "drift", "claims", "report"
]))
assert(expect_dependency(p, "segments", "features_5s"))
assert(expect_dependency(p, "published_features", "feature_audit"))
assert(expect_dependency(p, "splits", "pred_network"))
assert(expect_dependency(p, "pred_network", "scores"))
assert(expect_dependency(p, "curves", "pred_raw"))
assert(expect_dependency(p, "curves", "normalised"))
assert(expect_dependency(p, "normalised", "pred_normalised"))
assert(expect_dependency(p, "curves_5s", "pred_raw_5s"))
assert(expect_dependency(p, "pred_raw_5s", "scores"))
assert(expect_dependency(p, "curves", "pred_gru"))
assert(expect_dependency(p, "pred_gru_controls", "scores"))
assert(expect_dependency(p, "pred_line", "scores"))
assert(expect_dependency(p, "claims", "report"))
assert(expect_dependency(p, "features", "models"))
assert(expect_runtime(p, "pred_network", "Python"))
assert(expect_runtime(p, "scores", "R"))
assert(expect_serializer(p, "pred_network", ^ipc))
assert(expect_serializer(p, "scores", ^ipc))

-- Ingest: row counts documented by the dataset authors -------------------------
assert(expect_nrow(read_node(p.segments), 303493))
assert(expect_nrow(read_node(p.published_features), 2123))

-- Conservation: no segment is lost or invented between nodes -------------------
features = read_node(p.features)
assert(expect_nrow(features, 2123))
assert(expect_unique(pull(features, "segment")))
assert(expect_equal(sum(pull(features, "anomaly")), 434))
assert(expect_equal(sum(pull(features, "published_train")), 1594))
assert(expect_nrow(read_node(p.features_5s), 2123))
assert(expect_nrow(read_node(p.curves), 2123))
assert(expect_nrow(read_node(p.curves_5s), 2123))

-- 201 splits (1 published + 2 designs x (1 time + 99 controls)) x 2,123 segments
splits = read_node(p.splits)
assert(expect_nrow(splits, 201 * 2123))

-- 8 detectors x 2 variants x 201 splits x 2 scopes, plus the GRU: 13 splits x 2 scopes
scores = read_node(p.scores)
assert(expect_nrow(scores, 8 * 2 * 201 * 2 + 13 * 2))
assert(expect_no_na(scores, "f1"))
assert(expect_gte(min(pull(scores, "auc_pr")), 0.0))
assert(expect_lte(max(pull(scores, "auc_pr")), 1.0))

-- Statistics: a p-value from 99 controls lies between 0.01 and 1 ------------------
time_test = read_node(p.time_test)
assert(expect_nrow(time_test, 2 * 2 * 3))
assert(expect_gte(min(pull(time_test, "p_value")), 0.01))
assert(expect_lte(max(pull(time_test, "p_value")), 1.0))

print("pipeline structure and data contracts: all assertions passed")

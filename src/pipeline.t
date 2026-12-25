-- Do satellite anomaly detectors survive the future?
-- OPSSAT-AD: the published random split against two time-based splits.
--
-- Run with:  t run src/pipeline.t
-- All logic lives in pure functions in src/*.py and src/*.R. Nodes only call them.

intent {
  description: "Compare random and time-based evaluation of anomaly detectors on OPS-SAT telemetry",
  goal: "Measure how much a random split overstates performance on future data, and why",
  assumptions: [
    "data/ holds the unmodified files of Zenodo record 15108715",
    "No model setting is tuned on any test segment",
    "Controls match each time split in size, anomaly rate and channel mix"
  ]
}

p = pipeline {

  -- 1. Ingest: three independent sources -------------------------------------
  segments = node(command = read_csv("data/segments.csv"), serializer = ^ipc)
  published_features = node(command = read_csv("data/dataset.csv"), serializer = ^ipc)
  -- Results of a separate GPU run, shown next to ours; see colab/README.md
  gpu_results = node(command = read_csv("colab/results.csv"), serializer = ^ipc)

  -- 2. Features, from the telemetry as sampled and thinned to 5 seconds -------
  features = pyn(
    command = <{ build_features(segments) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  features_5s = pyn(
    command = <{ build_features(harmonise_sampling(segments, step=5)) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )

  -- The raw curves themselves: 256 evenly spaced points per segment, no features
  curves = pyn(
    command = <{ build_curves(segments, n_points=256) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  curves_5s = pyn(
    command = <{ build_curves(harmonise_sampling(segments, step=5), n_points=256) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )

  -- 3. Validation branch: our features against the authors' file --------------
  feature_audit = rn(
    command = <{
      audit_features(features, published_features,
                     setdiff(names(published_features), c("segment", "anomaly", "train", "channel", "sampling")))
    }>,
    functions = ["src/audit.R"],
    deserializer = [features: ^ipc, published_features: ^ipc],
    serializer = ^ipc
  )

  -- 4. Splits: published, two time-based, 99 matched controls for each --------
  splits = pyn(
    command = <{ build_splits(features, cutoff="2022-03-01", n_controls=99, seed=2137) }>,
    functions = ["src/splits.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )

  -- 5. Detectors in parallel: six on features, three on raw curves -----------------
  pred_logistic = pyn(
    command = <{ predict_variants(features, features_5s, splits, "logistic", feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [features: ^ipc, features_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_forest = pyn(
    command = <{ predict_variants(features, features_5s, splits, "random_forest", feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [features: ^ipc, features_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_xgboost = pyn(
    command = <{ predict_variants(features, features_5s, splits, "xgboost", feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [features: ^ipc, features_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_network = pyn(
    command = <{ predict_variants(features, features_5s, splits, "neural_network", feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [features: ^ipc, features_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_isolation = pyn(
    command = <{ predict_variants(features, features_5s, splits, "isolation_forest", feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [features: ^ipc, features_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  -- Control: is it the raw curve that helps, or only the normalisation?
  normalised = pyn(
    command = <{ build_normalised_features(curves, 256) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  normalised_5s = pyn(
    command = <{ build_normalised_features(curves_5s, 256) }>,
    functions = ["src/features.py"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  pred_normalised = pyn(
    command = <{ predict_variants(normalised, normalised_5s, splits, "xgboost", feature_names(), seed=2137, label="xgboost_normalised") }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [normalised: ^ipc, normalised_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  -- Two nodes, so that the slowest detector runs in parallel with itself
  pred_raw = pyn(
    command = <{ predict_splits(curves, splits, "raw_cnn", "as_sampled", curve_names(256), seed=2137, scale=False) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [curves: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_raw_5s = pyn(
    command = <{ predict_splits(curves_5s, splits, "raw_cnn", "harmonised", curve_names(256), seed=2137, scale=False) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [curves_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )

  -- Baseline without training: how badly does a straight line continue the curve?
  pred_line = pyn(
    command = <{ predict_variants(curves, curves_5s, splits, "straight_line", curve_names(256), seed=2137, scale=False) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = [curves: ^ipc, curves_5s: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  -- The GRU needs about two minutes per training on a CPU, so it gets 10 controls
  pred_gru = pyn(
    command = <{ predict_splits(curves, original_splits(splits), "gru", "as_sampled", curve_names(256), seed=2137, scale=False) }>,
    functions = ["src/features.py", "src/splits.py", "src/detectors.py"],
    deserializer = [curves: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  pred_gru_controls = pyn(
    command = <{ predict_splits(curves, first_controls(splits, "months_ahead", 10), "gru", "as_sampled", curve_names(256), seed=2137, scale=False) }>,
    functions = ["src/features.py", "src/splits.py", "src/detectors.py"],
    deserializer = [curves: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )

  -- The feature models once more, trained on the published split and kept, for predict.py
  models = pyn(
    command = <{ train_saved_models(features, feature_names(), seed=2137) }>,
    functions = ["src/features.py", "src/detectors.py"],
    deserializer = ^ipc
  )

  -- 6. Statistics in R ---------------------------------------------------------
  scores = rn(
    command = <{
      list(pred_logistic, pred_forest, pred_xgboost, pred_network, pred_isolation, pred_normalised, pred_raw, pred_raw_5s, pred_line,
           pred_gru, pred_gru_controls) |>
        lapply(function(predictions) score_predictions(label_predictions(predictions, features, splits))) |>
        dplyr::bind_rows()
    }>,
    functions = ["src/metrics.R"],
    deserializer = [
      pred_logistic: ^ipc,
      pred_forest: ^ipc,
      pred_xgboost: ^ipc,
      pred_network: ^ipc,
      pred_isolation: ^ipc,
      pred_normalised: ^ipc,
      pred_raw: ^ipc,
      pred_raw_5s: ^ipc,
      pred_line: ^ipc,
      pred_gru: ^ipc,
      pred_gru_controls: ^ipc,
      features: ^ipc,
      splits: ^ipc
    ],
    serializer = ^ipc
  )
  comparison = rn(
    command = <{ compare_with_controls(scores) }>,
    functions = ["src/compare.R"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  time_test = rn(
    command = <{ test_time_effect(scores) }>,
    functions = ["src/compare.R"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  f1_intervals = rn(
    command = <{
      list(pred_logistic, pred_forest, pred_xgboost, pred_network, pred_isolation, pred_normalised, pred_raw, pred_raw_5s, pred_line,
           pred_gru) |>
        lapply(function(predictions) {
          originals <- predictions[!grepl("-control-", predictions$split), ]
          bootstrap_f1(label_predictions(originals, features, splits),
                       block_minutes = 30, n_boot = 2000, seed = 2137)
        }) |>
        dplyr::bind_rows()
    }>,
    functions = ["src/metrics.R", "src/compare.R"],
    deserializer = [
      pred_logistic: ^ipc,
      pred_forest: ^ipc,
      pred_xgboost: ^ipc,
      pred_network: ^ipc,
      pred_isolation: ^ipc,
      pred_normalised: ^ipc,
      pred_raw: ^ipc,
      pred_raw_5s: ^ipc,
      pred_line: ^ipc,
      pred_gru: ^ipc,
      features: ^ipc,
      splits: ^ipc
    ],
    serializer = ^ipc
  )

  -- 7. Explanations: neighbours, sampling rate, drift ---------------------------
  proximity = rn(
    command = <{ summarise_proximity(features, splits, within_s = 60) }>,
    functions = ["src/context.R"],
    deserializer = [features: ^ipc, splits: ^ipc],
    serializer = ^ipc
  )
  campaigns = rn(
    command = <{ summarise_campaigns(features, cutoff = "2022-03-01") }>,
    functions = ["src/context.R"],
    deserializer = ^ipc,
    serializer = ^ipc
  )
  drift = rn(
    command = <{
      columns <- setdiff(names(features),
                         c("segment", "channel", "sampling", "anomaly", "published_train", "start_s", "end_s"))
      dplyr::bind_rows(
        summarise_drift(features, "as_sampled", columns, cutoff = "2022-03-01"),
        summarise_drift(features_5s, "harmonised", columns, cutoff = "2022-03-01")
      )
    }>,
    functions = ["src/context.R"],
    deserializer = [features: ^ipc, features_5s: ^ipc],
    serializer = ^ipc
  )

  -- 8. The report's conclusions, checked before it is rendered -------------------
  claims = rn(
    command = <{ check_claims(time_test, comparison, proximity, feature_audit) }>,
    functions = ["src/claims.R"],
    deserializer = [time_test: ^ipc, comparison: ^ipc, proximity: ^ipc, feature_audit: ^ipc],
    serializer = ^ipc
  )

  -- 9. Data product ------------------------------------------------------------------
  report = qn(
    script = "src/report.qmd",
    include = ["src/plots.R", "src/report.css"]
  )
}

built = build_pipeline(p, verbose = 1)
-- `t check` reads this file without building; build_pipeline() then returns a String.
if (type(built) != "String") {
  -- `pipeline-output` is the one folder T leaves out of its cache key. Copying the
  -- report anywhere else in the project would trigger a full rebuild next time.
  pipeline_copy(node = "report", target_dir = "pipeline-output")
  pipeline_copy(node = "models", target_dir = "pipeline-output")
}

# Agent guide: OPS-SAT time-split pipeline

Rules for AI agents and people working in this repository. Read
`T-LANGUAGE-REFERENCE.md` before writing T code; do not guess T functions.

## 1. What this project claims

Random splits overstate how well anomaly detectors work on *later* telemetry.
Each time split is compared with 99 random splits of identical composition.
Detectors on the published features lose much; detectors on normalised segments lose little.
Anything that weakens that comparison breaks the project, even if tests pass.

## 2. Environment

- Work only inside `nix develop`.
- NEVER run `pip install`, `install.packages()`, `conda` or `apt-get`.
- To add a package: edit `tproject.toml`, run `t update`, commit `flake.nix` and `flake.lock`.

## 3. Data

- `data/` is read-only: unmodified files of Zenodo record 15108715. NEVER edit, clean or re-save them.
- NEVER use `published_train` for anything except the published split.
- `segment` ids are not in time order. NEVER sort by id when time is meant; use `start_s`.
- January telemetry is sampled every 5 s, most June telemetry every 1 s. NEVER compare
  the two campaigns without saying which variant (`as_sampled` or `harmonised`) is used.

## 4. Leakage rules (specific to this project)

- NEVER fit a scaler, threshold, feature choice or hyperparameter on test segments.
- NEVER choose a model setting by looking at `scores`, `comparison` or the report.
  Use cross-validation inside the published training set.
- NEVER replace the matched controls with plain random splits: channel x class counts must match.
- NEVER edit `colab/colab_results.json`, `colab/gru_inputs.json`, `colab/transformer.json` or `colab/results.csv` by hand. NEVER present those numbers as pipeline results.
- NEVER compare the GRU's range with others without saying that it has 10 controls, not 99.
- NEVER credit the raw-curve network's result to deep learning alone: XGBoost on normalised features does nearly as well.
- NEVER describe the published-vs-months-ahead difference as "the effect of time".
  Only time split vs matched controls isolates it.

## 5. Pipeline

- Every step is a node in `src/pipeline.t`. Nodes only call functions from `src/`.
- Tables pass between Python and R as `^ipc`. NEVER write CSV files between nodes.
- NEVER read files, the clock or the network inside a node.
- Every random step takes an explicit seed argument.
- `models/feature_models.pkl` is a copy of the node `models`. NEVER edit it by hand. After changing features or feature
  models, build the pipeline and run `cp pipeline-output/models/artifact models/feature_models.pkl`.

## 6. Code traps to avoid

Python:
- NEVER use `inplace=True` or assign to a column of an argument. Use `.assign()`.
- NEVER use mutable default arguments.
- NEVER read global variables in a function; pass everything in.
- NEVER write `if df:` or `if not array:`. Test `len(...)`, `.empty` or `is None`.
- NEVER catch `Exception` to return a default. Let errors stop the build.
- NEVER compare floats with `==`. Use `pytest.approx` or `np.testing.assert_allclose`.
- NEVER replace `math.fsum` in `moving_average` with `np.convolve`: its rounding depends on the CPU.

R:
- NEVER call `setwd()`, `options()` or `<<-` in a function.
- Check lengths with `stopifnot()` before element-wise work; R recycles silently.
- NEVER use `tryCatch(..., error = function(e) NULL)`.
- State `relationship =` in every `dplyr` join.

## 7. Verification

Run all three before calling any task done:

```bash
nix develop --command python -B -m pytest
nix develop --command Rscript -e 'testthat::test_dir("tests/testthat", stop_on_failure = TRUE)'
nix develop --command t test --json
```

- A task is complete only when all pass and `t test --json` reports `"status": "passed"`.
- You are FORBIDDEN to edit assertions in `tests/`, files in `tests/fixtures/`, or
  thresholds in `src/claims.R` to make a failing build pass. The bug is in your code,
  or the finding has changed and a person must decide what the report says.

| Oracle | Source of truth |
|---|---|
| 18 features | The authors' `data/dataset.csv` |
| One segment's features | Calculated by hand in `test_features.py` |
| Logistic regression: F1 0.800, AUC-PR 0.931, AUC-ROC 0.969 | Table 3 of the paper |
| R metrics | scikit-learn, `tests/fixtures/reference_metrics.csv` |
| Fast neighbour search | Brute force in `test-context.R` |
| Splits | Conservation of counts per channel and class |

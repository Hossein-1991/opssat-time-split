# Do satellite anomaly detectors survive the future?

[![Test and build](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml)

A reproducible pipeline in **T**, **Python** and **R**, with everything pinned by **Nix**.
It tests whether anomaly detectors scored on a random split of ESA's OPS-SAT telemetry
still work on *later* telemetry.

**Answer:** hours ahead, yes. Months ahead, it depends on what the detector is shown.

| Months ahead (train Jan/Feb, test June), AUC-PR | Trained on the past only | Matched random splits | Gap |
|---|---:|---:|---:|
| Four supervised detectors on the 18 published features (mean) | 0.74 | 0.94 | **0.20** |
| Same, with sampling rates made equal | 0.80 | 0.94 | 0.13 |
| XGBoost on 18 features of the *normalised* signal | 0.93 | 0.96 | **0.03** |
| Straight line on the *normalised raw signal*, no training | 0.91 | 0.93 | 0.02 |
| CNN on the *normalised raw signal* | 0.94 | 0.96 | **0.02** |
| **GRU on the *normalised raw signal*** | **0.96** | 0.97 | **0.01** |

- **The published features do not survive the change of conditions.** Between February and June the sampling
  rate, duration and level of the signals changed, and the features carry those changes into the model.
- **Normalising each segment first fixes most of it**, for XGBoost and for networks on the raw curve.
- **The GRU is the best detector.** On the published split it reaches an F1 of 0.95, level with the best model in the paper (0.946).
- **A straight line without any training** ranks June segments better than every detector on the published features. Its alarm threshold does not carry over, though: its F1 there is only 0.65.
- **Hours ahead** (within June) there is hardly any loss: 0.96 against 0.97.

The GRU was compared with 10 random splits, all others with 99. The [report](#see-the-results-in-one-command) has the details and limits.

## The data

### Is it time series, or 18 features?

**Both.** The raw data is time series. Each piece of signal is then summarised as one row of
18 numbers. **Most models only see those 18 numbers.** Three detectors work on the curve itself: a CNN, a GRU and a straight line.

| File | What it holds | One row is |
|---|---|---|
| `data/segments.csv` | Raw time series, 303,493 rows | one sensor reading at one moment |
| `data/dataset.csv` | The authors' table, 2,123 rows | one whole segment, described by 18 features |

The pipeline starts from the time series and computes the 18 features itself.
The authors' table is used to check them.

**Step 1: the time series.** OPS-SAT was a small satellite run by ESA. The data comes from nine of its
sensor channels: three magnetometers (`CADC0872` to `CADC0874`) and six photodiodes, which measure light
(`CADC0884` to `CADC0894`). The signals are cut into **segments**, usually a few minutes long. ESA engineers and
machine learning experts labelled each segment as normal or anomaly.

![Four real segments: two normal smooth waves, one anomaly with a sudden jump, one that drops to zero](docs/images/segments.png)

The first rows of `data/segments.csv`:

| channel | timestamp | value | sampling | anomaly | segment |
|---|---|---:|---:|---:|---:|
| CADC0872 | 2022-06-01 23:42:54 | -0.0000214870 | 1 | 1 | 1 |
| CADC0872 | 2022-06-01 23:42:55 | -0.0000205077 | 1 | 1 | 1 |
| CADC0872 | 2022-06-01 23:42:56 | -0.0000210633 | 1 | 1 | 1 |

`sampling` is the number of seconds between readings. (`label` and `train` are left out here.)

**Step 2: one segment becomes one row.** Two of the segments pictured above, with 6 of their 18 features:

| segment | len | duration | n_peaks | diff_peaks | kurtosis | skew | … | anomaly |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 85 | 174 | 173 | 1 | 45 | -1.47 | -0.03 | … | 0 |
| 214 | 400 | 399 | 2 | 2 | -1.32 | -0.05 | … | 1 |

<details>
<summary>All 18 features in plain words</summary>

| Feature | Meaning |
|---|---|
| `mean`, `var`, `std` | Average, variance and standard deviation of the values |
| `skew`, `kurtosis` | Is the distribution of values lopsided? Does it have heavy tails? |
| `len` | Number of readings |
| `duration` | Length in seconds |
| `len_weighted` | Number of readings × seconds between them |
| `gaps_squared` | Sum of the squared time gaps between readings; large if data is missing |
| `n_peaks` | Number of clear peaks |
| `smooth10_n_peaks`, `smooth20_n_peaks` | The same, after smoothing over 10 or 20 readings |
| `var_div_duration`, `var_div_len` | Variance divided by duration, or by number of readings |
| `diff_var`, `diff_peaks` | Variance and peaks of the change from one reading to the next |
| `diff2_var`, `diff2_peaks` | Variance and peaks of the change of that change |

</details>

**Step 2b: or the curve itself.** For the detectors on curves, each segment is stretched or squeezed to
256 evenly spaced points, then centred and scaled by its own mean and standard deviation. Only the *shape* is left:
they cannot see how strong the signal was or how long it lasted, and can hardly tell how often it was read.

### When was it recorded?

In two periods, with nothing in between:

| Period | Segments | Anomalies | Seconds between readings |
|---|---:|---:|---|
| 4 January to 11 February 2022 | 1,026 | 106 (10%) | 5 on all channels |
| 1 to 2 June 2022 (about 15 hours) | 1,097 | 328 (30%) | 1 on five channels, 5 on two |

## How the data is split

A split divides the 2,123 segments into **training** (the model learns from them) and **test**
(the model is judged on them). A segment always goes to one side as a whole.

![Training and test segments in time order for the published split, the two time splits and one matched control for each](docs/images/splits.png)

| Split | How it is made | Training (anomalies) | Test (anomalies) |
|---|---|---:|---:|
| **Published** | Random, by the dataset's authors | 1,594 (321) | 529 (113) |
| **Months ahead** | January and February for training, June for test | 1,026 (106) | 1,097 (328) |
| **Hours ahead** | Oldest 1,594 for training, newest 529 for test. The cut is on 2 June at 05:51 UTC | 1,594 (259) | 529 (175) |

### The matched controls

Months ahead does not only change *time*. Compared with the published split it also has fewer training
segments and more anomalies in the test set. If the score drops, any of these could be the reason.

So each time split gets **99 random twins**. A twin puts exactly as many segments of every channel and class
into training as the time split does, but picks *which ones* at random. For example, channel `CADC0872`
has 131 anomalies:

| | Training | Test | Which ones go to training? |
|---|---:|---:|---|
| Months ahead | 53 | 78 | the 53 from January and February |
| Each of its 99 twins | 53 | 78 | any 53, chosen at random |

The same is done for all channels, for normal and anomalous segments. The only difference left is time.
If the time split scores lower than its twins, time order is the reason.

**In total:** 1 published + 2 time splits + 2 × 99 twins = **201 splits**.

### Two versions of the telemetry

In June most channels were read five times as often, which alone changes features such as `len`.
All 201 splits therefore run twice:

- **As sampled:** the original readings.
- **Thinned to 5 s:** the 1-second segments keep one reading per 5 seconds, so both periods look alike. The features are then computed again.

## See the results in one command

You only need [Docker](https://docs.docker.com/get-docker/). The image holds the finished pipeline: environment, results
and report. Nothing is trained again.

```bash
docker run --rm -v "$(pwd)/output:/output" ghcr.io/hossein-1991/opssat-time-split
```

Then open `output/artifact/report.html`. GitHub builds this image from scratch, with Nix inside, after every
successful check of the main branch.

## Reproduce it

**Windows with WSL2, or Ubuntu:** one script installs Nix if needed, runs the tests, builds
everything and opens the report.

```bash
git clone https://github.com/Hossein-1991/opssat-time-split
cd opssat-time-split && bash setup-wsl.sh
```

**With Nix already installed:**

```bash
nix develop --accept-flake-config --command t run --failfast src/pipeline.t
```

The report appears at `pipeline-output/report/artifact/report.html`. The first run
downloads the environment and then takes about 45 minutes on two CPU cores.
Running it again takes seconds, because every node is cached. Nix must be allowed to use the
`rstats-on-nix` binary cache, otherwise it compiles T itself; `setup-wsl.sh` shows the two settings.

<details>
<summary>With Docker, building everything yourself</summary>

```bash
docker build -t opssat-time-split .
docker run --rm -v "$(pwd)/output:/output" opssat-time-split
```

</details>

## The pipeline

```mermaid
flowchart LR
  segments[(segments.csv)] --> features & features_5s
  published[(dataset.csv)] --> feature_audit
  features --> feature_audit & splits
  segments --> curves & curves_5s
  curves & curves_5s --> normalised & normalised_5s
  features & features_5s & curves & curves_5s & normalised & normalised_5s & splits --> models

  subgraph models [Nine detectors in parallel]
    direction TB
    pred_logistic
    pred_forest
    pred_xgboost
    pred_network
    pred_isolation
    pred_normalised
    pred_raw
    pred_raw_5s
    pred_line
    pred_gru
    pred_gru_controls
  end

  models --> scores & f1_intervals
  scores --> comparison & time_test
  features & splits --> proximity
  features --> campaigns
  features & features_5s --> drift
  comparison & time_test & proximity & feature_audit --> claims
  gpu[(Colab results)] --> report
  claims & comparison & time_test & f1_intervals & proximity & campaigns & drift --> report[[Quarto report]]

  classDef py fill:#dbeafc,stroke:#257de0,color:#191919
  classDef r fill:#fde6da,stroke:#f47230,color:#191919
  class features,features_5s,curves,curves_5s,normalised,normalised_5s,splits,pred_logistic,pred_forest,pred_xgboost,pred_network,pred_isolation,pred_normalised,pred_raw,pred_raw_5s,pred_line,pred_gru,pred_gru_controls py
  class feature_audit,scores,comparison,time_test,f1_intervals,proximity,campaigns,drift,claims r
```

Blue nodes run Python, orange nodes run R. Tables pass between them as Apache Arrow (`^ipc`).

| Step | Nodes | Language | Why there |
|---|---|---|---|
| Ingest | `segments`, `published_features`, `gpu_results` | T | Three independent sources |
| Features | `features`, `features_5s` | Python | SciPy signal processing |
| Raw curves | `curves`, `curves_5s` | Python | Same length and scale for every segment |
| Control | `normalised`, `normalised_5s` | Python | The 18 features of those curves |
| Validation | `feature_audit` | R | Our features against the authors' file |
| Splits | `splits` | Python | 1 published, 2 time-based, 198 matched controls |
| Models | `pred_*` | Python | scikit-learn, XGBoost and PyTorch |
| Statistics | `scores`, `comparison`, `time_test`, `f1_intervals` | R | Permutation test, block bootstrap |
| Explanation | `proximity`, `campaigns`, `drift` | R | Neighbours, sampling rate, feature drift |
| Product | `claims`, `report` | R, Quarto | The build stops if the conclusions no longer hold |

The GRU takes about two minutes per training on a CPU. It therefore has 10 matched controls instead of 99, and
runs only on the telemetry as sampled. A separate GPU run with 99 controls, which also covers an LSTM and the pretrained model
Chronos-3, is in [`colab/`](colab/README.md). That run is not pinned by Nix.

## Tests

```bash
nix develop --command python -B -m pytest
nix develop --command Rscript -e 'testthat::test_dir("tests/testthat", stop_on_failure = TRUE)'
nix develop --command t test --json
```

The expected values come from outside the code being tested:

- the authors' published feature file (all 2,123 segments)
- the paper's logistic regression result (F1 0.800)
- calculations by hand, and scikit-learn as the reference for the R metrics
- conservation laws, such as equal counts per channel and class in every control

GitHub Actions runs all of this on every push. [`AGENTS.md`](AGENTS.md) sets the rules for AI coding agents.

## Code map

All logic is in small functions in `src/`. `src/pipeline.t` only connects them. New here? Read the files in this order:
[`pipeline.t`](src/pipeline.t) → [`splits.py`](src/splits.py) → [`detectors.py`](src/detectors.py) →
[`compare.R`](src/compare.R) → [`report.qmd`](src/report.qmd).

```mermaid
flowchart TB
  data[("data/<br>raw telemetry")] --> features["features.py<br>signals to 18 numbers or a curve"]
  features --> splits["splits.py<br>who trains, who is tested"]
  features --> detectors["detectors.py<br>train and predict"]
  splits --> detectors
  detectors --> metrics["metrics.R<br>F1, AUC-PR, AUC-ROC"]
  metrics --> compare["compare.R<br>time split against controls"]
  features --> audit["audit.R<br>same as the authors' features?"]
  features & splits --> context["context.R<br>why is June harder?"]
  compare & audit & context --> claims["claims.R<br>do the conclusions still hold?"]
  claims --> report["report.qmd + plots.R<br>the report"]
  compare & context --> report
  colab[("colab/results.csv")] --> report

  classDef py fill:#dbeafc,stroke:#257de0,color:#191919
  classDef r fill:#fde6da,stroke:#f47230,color:#191919
  class features,splits,detectors py
  class metrics,compare,audit,context,claims,report r
```

Blue files are Python, orange files are R.

### Where do I look to change something?

| I want to... | Go to |
|---|---|
| add or change a feature | `segment_features()` and `feature_names()` in `features.py` |
| add a split | `build_splits()` in `splits.py` |
| add a detector | `fit_score()` in `detectors.py`, a `pred_*` node in `pipeline.t` (also listed in `scores` and `f1_intervals`), a name in `detector_labels()` in `plots.R` |
| change the GRU's training | `recurrent_probability()` in `detectors.py` |
| add a metric | `flag_metrics()` or `score_predictions()` in `metrics.R` |
| change what the report concludes | `check_claims()` in `claims.R` together with the text in `report.qmd` |
| add a package | `tproject.toml`, then `t update` |

A new node also has to be added to the list in `tests/test-pipeline.t`.

### Every function in `src/`

Click a file to open its list.

<details>
<summary><b>src/pipeline.t</b>: the order of all 31 steps</summary>

| Part | Nodes | Calls |
|---|---|---|
| 1. Read the files | `segments`, `published_features`, `gpu_results` | `read_csv()` |
| 2. Features and curves | `features`, `features_5s`, `curves`, `curves_5s` | `features.py` |
| 3. Check against the authors | `feature_audit` | `audit.R` |
| 4. Splits | `splits` | `splits.py` |
| 5. Detectors | `normalised`, `normalised_5s`, 11 `pred_*` nodes | `features.py`, `splits.py`, `detectors.py` |
| 6. Statistics | `scores`, `comparison`, `time_test`, `f1_intervals` | `metrics.R`, `compare.R` |
| 7. Explanations | `proximity`, `campaigns`, `drift` | `context.R` |
| 8. Conclusions | `claims` | `claims.R` |
| 9. Report | `report` | `report.qmd`, `plots.R`, `report.css` |

Names ending in `_5s` use the telemetry thinned to one value every 5 seconds.

</details>

<details>
<summary><b>src/features.py</b>: from raw signals to model inputs</summary>

| Function | What it does | Used by |
|---|---|---|
| `build_features` | One row per segment: channel, label, start, end and the 18 features | nodes `features`, `features_5s` |
| `segment_features` | The 18 features of one segment | `build_features`, `build_normalised_features` |
| `feature_names` | The 18 names, in the authors' order | all detectors on features |
| `count_peaks` | Counts peaks of at least 10% of the signal's range | `segment_features` |
| `moving_average` | Smooths a signal, with the same rounding on every CPU | `segment_features` |
| `build_curves` | One row per segment: 256 points of its normalised curve | nodes `curves`, `curves_5s` |
| `resample_curve` | Stretches one segment to 256 points, mean 0, standard deviation 1 | `build_curves` |
| `curve_names` | Column names `p000` to `p255` | all detectors on curves |
| `build_normalised_features` | The 18 features, computed on the normalised curves | nodes `normalised`, `normalised_5s` |
| `harmonise_sampling` | Keeps one value every 5 seconds | the `_5s` nodes |
| `epoch_seconds` | Timestamps as seconds since 1970 | the functions above |

</details>

<details>
<summary><b>src/splits.py</b>: who trains and who is tested</summary>

| Function | What it does | Used by |
|---|---|---|
| `build_splits` | All 201 splits in one long table | node `splits` |
| `published_split` | The authors' random split | `build_splits` |
| `months_ahead_split` | Train before 1 March 2022, test after | `build_splits` |
| `chronological_split` | Train on the oldest 1,594 segments, test on the rest ("hours ahead") | `build_splits` |
| `matched_random_split` | A random control with the same count per channel and class as a time split | `build_splits` |
| `original_splits` | Only the published and the two time splits | node `pred_gru` |
| `first_controls` | Only the first few controls of one time split | node `pred_gru_controls` |

Split names say what they are: `months_ahead-time-000` is the time split, `months_ahead-control-001` its first control.

</details>

<details>
<summary><b>src/detectors.py</b>: all detectors</summary>

| Function or class | What it does | Used by |
|---|---|---|
| `predict_variants` | Runs `predict_splits` on the original and the 5-second telemetry | most `pred_*` nodes |
| `predict_splits` | For every split: train on its training part, predict its test part | `predict_variants`, CNN and GRU nodes |
| `fit_score` | Chooses the detector by name; returns a score and a 0/1 alarm per segment | `predict_splits` |
| `standardise` | Scales features using normal training segments only | `predict_splits` |
| `network_score` | Chooses the training function for a network | `fit_score` |
| `train_network` | The training loop shared by all networks | the three `*_probability` functions |
| `anomaly_probability` | Turns a trained network's output into probabilities | the three `*_probability` functions |
| `dense_probability`, `make_dense_network` | Neural network on features, average of three | name `neural_network` |
| `convolution_probability`, `CurveNetwork` | CNN on curves | name `raw_cnn` |
| `recurrent_probability`, `RecurrentNetwork` | **GRU on curves** | name `gru` |
| `line_error` | How badly a straight line continues the curve; no training | name `straight_line` |
| `as_float_tensor` | Copies a table into PyTorch's format | `train_network`, `anomaly_probability` |

`logistic`, `random_forest`, `xgboost` and `isolation_forest` come from libraries and are set up directly in `fit_score`.

</details>

<details>
<summary><b>src/metrics.R</b> and <b>src/compare.R</b>: scores and statistics</summary>

| Function | What it does | Used by |
|---|---|---|
| `label_predictions` | Adds the true label and the split to each prediction | nodes `scores`, `f1_intervals` |
| `score_predictions` | All metrics per detector and split, on the full test set and on the future part | node `scores` |
| `flag_metrics` | F1, precision, recall and Matthews correlation | `score_predictions` |
| `auc_pr`, `auc_roc` | How well anomalies are ranked above normal segments | `score_predictions` |
| `compare_with_controls` | Per detector: time split against the mean and 95% range of its controls | node `comparison` |
| `test_time_effect` | One p-value per design, from the mean of the four supervised detectors on features | node `time_test` |
| `permutation_p` | How many controls score as low as the time split? | `test_time_effect` |
| `supervised_detectors` | The names of those four detectors | `test_time_effect` |
| `bootstrap_f1` | 95% interval for F1, by resampling 30-minute blocks | node `f1_intervals` |
| `withr_seed` | Uses a fixed seed, then restores the old random state | `bootstrap_f1` |

</details>

<details>
<summary><b>src/audit.R</b>, <b>src/context.R</b> and <b>src/claims.R</b>: checks and explanations</summary>

| Function | What it does | Used by |
|---|---|---|
| `audit_features` | Counts the segments where our features differ from the authors' file | node `feature_audit` |
| `summarise_proximity` | Share of test segments with a training segment at most a minute away | node `proximity` |
| `nearest_train_gap` | Seconds to the closest training segment on the same channel | `summarise_proximity` |
| `summarise_campaigns` | Segments, anomalies and sampling rate, winter against June | node `campaigns` |
| `summarise_drift` | How far each feature moved between winter and June | node `drift` |
| `ks_distance` | Distance between two distributions, from 0 to 1 | `summarise_drift` |
| `check_claims` | Tests the report's 12 conclusions; **stops the build** if one is no longer true | node `claims` |

</details>

<details>
<summary><b>src/report.qmd</b> and <b>src/plots.R</b>: the report</summary>

`report.qmd` reads finished tables from the pipeline and trains nothing. The results in its text are filled in from those tables.

| Function in `plots.R` | What it does |
|---|---|
| `plot_timeline` | When each segment was recorded |
| `plot_comparison` | Time split against its controls, per detector |
| `plot_drift` | How far each feature moved |
| `detector_labels`, `design_labels`, `variant_labels` | Readable names for the figures |
| `report_theme` | One look for all figures |

`report.css` holds the web page's styling.

</details>

### The tables between the steps

| Table | Rows | One row is | Main columns |
|---|---:|---|---|
| `segments` | 303,493 | one measurement | `segment`, `channel`, `timestamp`, `value`, `anomaly` |
| `features` | 2,123 | one segment | `segment`, `channel`, `anomaly`, `start_s`, 18 features |
| `curves` | 2,123 | one segment | `segment`, `anomaly`, `p000` to `p255` |
| `splits` | 426,723 | one segment in one of 201 splits | `split`, `design`, `kind`, `rep`, `segment`, `is_train`, `future` |
| `pred_*` | up to 326,258 | one prediction | `detector`, `variant`, `split`, `segment`, `score`, `flag` |
| `scores` | 6,458 | one detector on one split | `detector`, `variant`, `split`, `scope`, `f1`, `auc_pr`, `auc_roc` |
| `comparison` | 198 | one detector and metric against its controls | `time_value`, `control_mean`, `control_low`, `control_high`, `gap` |
| `time_test` | 12 | one test | `design`, `variant`, `metric`, `gap`, `p_value` |
| `claims` | 12 | one conclusion of the report | `claim`, `holds` |

`variant` is `as_sampled` (original telemetry) or `harmonised` (thinned to 5 seconds).

### Everything outside `src/`

| Path | What it is |
|---|---|
| [`data/`](data/README.md) | The two raw files from Zenodo, never edited, with checksums |
| [`colab/`](colab/README.md) | The GPU notebook, what it returned, and `make_table.py`, which turns that into `results.csv` |
| `tests/python/` | Tests for `features.py`, `splits.py`, `detectors.py` and the Colab table |
| `tests/testthat/` | Tests for `metrics.R`, `compare.R`, `context.R`, `audit.R` and `claims.R` |
| `tests/test-pipeline.t` | Tests for the finished pipeline: its steps, row counts and value ranges |
| `tests/fixtures/` | Reference metrics from scikit-learn, and the script that made them |
| `docs/` | The figures in this README, and the script that draws them |
| `tproject.toml` | The packages this project needs |
| `flake.nix`, `flake.lock` | The exact versions, written by `t update` |
| `Dockerfile`, `.dockerignore` | The recipe for the Docker image |
| `.github/workflows/pipeline.yml` | What GitHub does on every push: test, build, publish the image |
| `setup-wsl.sh` | One-command setup for Ubuntu and WSL2 |
| `AGENTS.md`, `T-LANGUAGE-REFERENCE.md`, `.claude/` | Rules and T documentation for AI coding agents |

T 0.56.1 uses the whole project folder as the input of every node. Rerunning an unchanged
project is instant, but editing any file rebuilds all nodes.

## Data and licence

Data: B. Ruszczak, *OPSSAT-AD - anomaly detection dataset for satellite telemetry*,
[doi:10.5281/zenodo.15108715](https://doi.org/10.5281/zenodo.15108715), CC BY 4.0, unmodified.
Paper: Ruszczak et al., *Scientific Data* 12, 710 (2025),
[doi:10.1038/s41597-025-05035-3](https://doi.org/10.1038/s41597-025-05035-3).
The code is under the MIT licence.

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

```
opssat-time-split/
├── src/                          # all the code of the project
│   ├── pipeline.t                #   START HERE: the 31 steps and how they connect
│   ├── features.py               #   raw signal -> 18 features, or a normalised curve of 256 points
│   ├── splits.py                 #   published split, two time splits, 99 random controls for each
│   ├── detectors.py              #   all detectors: GRU, CNN, XGBoost, straight line, ...
│   ├── metrics.R                 #   F1, precision, recall, MCC, AUC-PR, AUC-ROC
│   ├── compare.R                 #   time split vs controls: gap, p-value, F1 intervals
│   ├── audit.R                   #   are our features the same as the authors' file?
│   ├── context.R                 #   why June is harder: neighbours, sampling rate, drift
│   ├── claims.R                  #   stops the build if a conclusion no longer holds
│   ├── plots.R                   #   the report's figures
│   ├── report.qmd                #   the report: text, tables and figures
│   └── report.css                #   the report's styling
├── data/                         # raw data from Zenodo, never edited
│   ├── segments.csv              #   the signals: 303,493 measurements
│   ├── dataset.csv               #   the authors' 18 features for 2,123 segments
│   ├── SHA256SUMS                #   checksums, to prove the files are unchanged
│   └── README.md                 #   source and licence of the data
├── colab/                        # the extra GPU run, outside the pipeline
│   ├── opssat_rnn_and_zero_shot.ipynb  # GRU, CNN, LSTM and Chronos-3
│   ├── colab_results.json        #   what the notebook returned, unchanged
│   ├── make_table.py             #   turns the JSON file into results.csv
│   ├── results.csv               #   the table the report shows
│   └── README.md                 #   how the run was done
├── tests/
│   ├── python/                   #   tests of features, splits, detectors and the Colab table
│   ├── testthat/                 #   tests of the R functions
│   ├── test-pipeline.t           #   tests of the finished pipeline: steps, row counts, value ranges
│   └── fixtures/                 #   reference metrics made with scikit-learn
├── docs/
│   ├── make_figures.R            #   draws the two figures of this README
│   └── images/                   #   those two figures
├── tproject.toml                 # the R and Python packages this project needs
├── flake.nix, flake.lock         # exact versions of everything, for Nix
├── Dockerfile, .dockerignore     # recipe for the Docker image
├── .github/workflows/pipeline.yml  # GitHub: test, build, publish the Docker image
├── setup-wsl.sh                  # one-command setup for Ubuntu and WSL2
├── pytest.ini                    # settings for the Python tests
├── AGENTS.md                     # rules for AI coding agents
├── T-LANGUAGE-REFERENCE.md       # short reference of the T language
├── .claude/                      # T instructions for AI coding agents
├── .envrc, .vscode/, .gitignore  # small settings for direnv, VS Code and Git
└── LICENSE                       # MIT
```

T 0.56.1 uses the whole project folder as the input of every node. Rerunning an unchanged
project is instant, but editing any file rebuilds all nodes.

## Data and licence

Data: B. Ruszczak, *OPSSAT-AD - anomaly detection dataset for satellite telemetry*,
[doi:10.5281/zenodo.15108715](https://doi.org/10.5281/zenodo.15108715), CC BY 4.0, unmodified.
Paper: Ruszczak et al., *Scientific Data* 12, 710 (2025),
[doi:10.1038/s41597-025-05035-3](https://doi.org/10.1038/s41597-025-05035-3).
The code is under the MIT licence.

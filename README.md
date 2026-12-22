# Do satellite anomaly detectors survive the future?

[![Test and build](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml)

A reproducible pipeline in **T**, **Python** and **R**, with everything pinned by **Nix**.
It tests whether anomaly detectors scored on a random split of ESA's OPS-SAT telemetry
still work on *later* telemetry.

**Answer:** hours ahead, yes. Months ahead, clearly less.

| Mean of four supervised detectors | Trained on the past only | Matched random splits | Gap |
|---|---:|---:|---:|
| **Months ahead** (Jan/Feb → June), AUC-PR | 0.74 | 0.94 | 0.20 |
| Same, with sampling rates made equal | 0.81 | 0.94 | 0.13 |
| **Hours ahead** (within June), AUC-PR | 0.96 | 0.97 | 0.01 |

About a third of the months-ahead gap goes with a change in sampling rate: most channels
went from one reading every 5 seconds to one every second. The report has the details and limits.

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
downloads the environment and then takes about 15 minutes on two CPU cores.
Running it again takes seconds, because every node is cached. Nix must be allowed to use the
`rstats-on-nix` binary cache, otherwise it compiles T itself; `setup-wsl.sh` shows the two settings.

<details>
<summary>With Docker instead of Nix</summary>

```bash
docker build -t opssat-time-split .
mkdir -p output
docker run --rm -v "$(pwd)/output:/output" opssat-time-split
```

</details>

## The pipeline

```mermaid
flowchart LR
  segments[(segments.csv)] --> features & features_5s
  published[(dataset.csv)] --> feature_audit
  features --> feature_audit & splits
  features & features_5s & splits --> models

  subgraph models [Five detectors in parallel]
    direction TB
    pred_logistic
    pred_forest
    pred_boosting
    pred_network
    pred_isolation
  end

  models --> scores & f1_intervals
  scores --> comparison & time_test
  features & splits --> proximity
  features --> campaigns
  features & features_5s --> drift
  comparison & time_test & proximity & feature_audit --> claims
  claims & comparison & time_test & f1_intervals & proximity & campaigns & drift --> report[[Quarto report]]

  classDef py fill:#dbeafc,stroke:#257de0,color:#191919
  classDef r fill:#fde6da,stroke:#f47230,color:#191919
  class features,features_5s,splits,pred_logistic,pred_forest,pred_boosting,pred_network,pred_isolation py
  class feature_audit,scores,comparison,time_test,f1_intervals,proximity,campaigns,drift,claims r
```

Blue nodes run Python, orange nodes run R. Tables pass between them as Apache Arrow (`^ipc`).

| Step | Nodes | Language | Why there |
|---|---|---|---|
| Ingest | `segments`, `published_features` | T | Two independent sources |
| Features | `features`, `features_5s` | Python | SciPy signal processing |
| Validation | `feature_audit` | R | Our features against the authors' file |
| Splits | `splits` | Python | 1 published, 2 time-based, 198 matched controls |
| Models | `pred_*` | Python | scikit-learn and PyTorch |
| Statistics | `scores`, `comparison`, `time_test`, `f1_intervals` | R | Permutation test, block bootstrap |
| Explanation | `proximity`, `campaigns`, `drift` | R | Neighbours, sampling rate, feature drift |
| Product | `claims`, `report` | R, Quarto | The build stops if the conclusions no longer hold |

### Why matched controls?

A time split changes more than time: it also changes the amount of training data, the share
of anomalies and the mix of channels. Each time split is therefore compared with 99 random
splits that have exactly the same number of segments per channel and class on each side.
Only the time order differs.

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

## Layout

```
data/              raw files from Zenodo, read-only, with checksums
src/pipeline.t     the graph; nodes only call functions
src/*.py, src/*.R  pure functions
src/report.qmd     the report
tests/             pytest, testthat, T pipeline tests, reference fixtures
```

T 0.56.1 uses the whole project folder as the input of every node. Rerunning an unchanged
project is instant, but editing any file rebuilds all nodes.

## Data and licence

Data: B. Ruszczak, *OPSSAT-AD - anomaly detection dataset for satellite telemetry*,
[doi:10.5281/zenodo.15108715](https://doi.org/10.5281/zenodo.15108715), CC BY 4.0, unmodified.
Paper: Ruszczak et al., *Scientific Data* 12, 710 (2025),
[doi:10.1038/s41597-025-05035-3](https://doi.org/10.1038/s41597-025-05035-3).
The code is under the MIT licence.

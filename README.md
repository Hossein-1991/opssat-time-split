# Do satellite anomaly detectors survive the future?

[![Test and build](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml)

- **The published features do not survive the change of conditions.** Between February and June the sampling
  rate, duration and level of the signals changed, and the features carry those changes into the model.
- **Normalising each segment first fixes most of it**, for XGBoost and for networks on the raw curve.
- **The GRU is the best detector.** On the published split it reaches an F1 of 0.95 in the pipeline, level with the best model in the paper (0.946). Over five random seeds on a GPU it ranges from 0.92 to 0.95.
- **A straight line without any training** ranks June segments better than every detector on the published features. Its alarm threshold does not carry over, though: its F1 there is only 0.65.
- **Hours ahead** (within June) there is hardly any loss: 0.96 against 0.97.

The GRU was compared with 10 random splits, all others with 99. The [report](#see-the-results-in-one-command) has the details and limits.

## The data

**In short:** sensors on a satellite measure the same thing again and again. The recording is cut into pieces.
Experts looked at every piece and marked it as *normal* or *anomaly*. The task: given a new piece, say which one it is.

The satellite is OPS-SAT, a small satellite run by ESA. Four words are used everywhere in this project:

| Word | Meaning | In this dataset |
|---|---|---|
| **Reading** | One number, measured by one sensor at one moment | 303,493 readings |
| **Segment** | One piece of signal: many readings in a row, usually a few minutes long | 2,123 segments |
| **Channel** | The sensor that measured it | 9 channels: 3 magnetometers (magnetic field) and 6 photodiodes (light) |
| **Label** | What the experts decided, one label for each whole segment | 1,689 normal, 434 anomalies |

### What does an anomaly look like?

Eight real segments. Blue is normal, orange is an anomaly.

![Eight real segments. Magnetometer: a normal smooth wave, and anomalies that drop to zero, stay at zero for a minute, or have a sudden spike. Photodiode: a normal smooth hill, and anomalies with a short dip, two falls to zero, or three bumps](docs/images/segments.png)

A normal signal changes slowly and smoothly. In many anomalies, something breaks that smooth curve: a jump, a gap or a spike.
Others are harder to see, such as the three bumps at the bottom right: that curve is smooth, but it has the wrong form.

The dataset only says *normal* or *anomaly*. It does not say what went wrong; the short descriptions in the figure are ours.

### What is in the two files?

Both files describe the same segments. Here is segment 104, the one that drops to zero, in each of them.

**`data/segments.csv` is the signal itself. One row is one reading**, so segment 104 has 175 rows, one per second.
These are the rows where it drops:

| segment | channel | timestamp | value | anomaly |
|---:|---|---|---:|---:|
| 104 | CADC0872 | 2022-06-02 05:47:08 | 0.0000194 | 1 |
| 104 | CADC0872 | 2022-06-02 05:47:09 | 0.0000191 | 1 |
| 104 | CADC0872 | 2022-06-02 05:47:10 | **0** | 1 |
| 104 | CADC0872 | 2022-06-02 05:47:11 | **0** | 1 |

`anomaly` is 1 in all 175 rows, also where the signal looks fine, because the label belongs to the whole segment.

**`data/dataset.csv` is a summary, made by the dataset's authors. One row is one segment**, so segment 104 has a single row:

| segment | channel | len | duration | n_peaks | skew | … | anomaly |
|---:|---|---:|---:|---:|---:|---|---:|
| 104 | CADC0872 | 175 | 174 | 2 | 0.06 | … | 1 |

That is why one file has 303,493 rows and the other only 2,123.

### What does a detector receive?

A detector gets one segment and returns one answer. Segments have different lengths, from 8 to 1,040 readings, so each
one is first brought into a form with a fixed size. This project compares two forms:

![Segment 104 three times: its 175 raw readings, a list with some of its 18 features, and its curve of 256 normalised points](docs/images/forms.png)

| Form | What it is | Used by |
|---|---|---|
| **1. Features** | 18 numbers that describe the segment, such as its average and its number of peaks | Logistic regression, random forest, XGBoost, neural network, isolation forest |
| **2. Curve** | The signal itself, as 256 evenly spaced and normalised points | GRU, CNN, straight line |

The pipeline calculates both forms from `segments.csv`. The authors' summary is used to check our features.
The curve is explained step by step in [What the GRU and the CNN see](#what-the-gru-and-the-cnn-see).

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

### When was it recorded?

In two periods, with nothing in between. This gap is what makes the project's question possible: does a detector that
learned from the first period still work in the second?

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

## What the GRU and the CNN see

They get no features. They get the **whole segment**, from its first to its last reading, as 256 numbers, and
return one number: the probability that the segment is an anomaly. They do not say *where* in the segment the problem is.
The straight line gets the same 256 numbers. Two things happen to a segment first.

**1. Resizing to 256 points.** A GRU gets a list of numbers and does not know how much time lies between them. The same
10-second signal therefore looks different when it is read more often:

| | The list the GRU would get | Resized to 5 points |
|---|---|---|
| One reading every 5 seconds, as in January | `2, 4, 8` | `2, 3, 4, 6, 8` |
| One reading every second, as in most June signals | `2, 2.4, 2.8, 3.2, 3.6, 4, 4.8, 5.6, 6.4, 7.2, 8` | `2, 3, 4, 6, 8` |

Resizing reads the signal at evenly spaced moments. Where a moment falls between two readings, it takes the
value on the straight line between them: at 2.5 seconds, halfway between 2 and 4, that is 3. The project uses 256 points instead of 5.

| Segments | Number | Effect |
|---|---:|---|
| Shorter than 256 readings | 1,748 | Points are filled in. This adds no new information. |
| Longer than 256 readings | 371 | Some detail is lost. A spike of a single reading can disappear. |
| Exactly 256 readings | 4 | Almost no change |

**2. Normalising.** Subtract the segment's own mean, then divide by its own standard deviation:

| | Before | After |
|---|---|---|
| Signal A | `10, 10, 10, 20, 10` | `-0.5, -0.5, -0.5, 2, -0.5` |
| Signal B | `1000, 1000, 1000, 2000, 1000` | `-0.5, -0.5, -0.5, 2, -0.5` |

Both signals are now the same. The GRU cannot know that one was around 10 and the other around 1000. What is left is the
pattern "flat, jump, back". This project calls that pattern the **shape**. How strong the signal was and how long it
lasted are no longer visible.

The code is `resample_curve()` in [`src/features.py`](src/features.py).

### The exact CNN and GRU

Both read the same 256 points, both are small, and both end in the same way: take the mean and the maximum over the
whole signal, then let one last layer turn those numbers into a probability. The mean says how common a pattern is, the maximum whether it occurs at all.

```mermaid
flowchart LR
  curve["256 points"] --> conv["CNN: 4 convolution layers<br>look for local patterns"] --> pool1["mean and maximum<br>64 numbers"] --> out1["dropout, 1 output"]
  curve --> gru["GRU: 32 units forwards,<br>32 units backwards"] --> pool2["mean and maximum<br>128 numbers"] --> out2["dropout, 1 output"]
```

**CNN, layer by layer** (7,409 parameters)

| Layer | Filters | Kernel | Stride | Output: channels × length |
|---|---:|---:|---:|---:|
| Input | | | | 1 × 256 |
| Convolution 1 | 16 | 9 | 4 | 16 × 64 |
| Convolution 2 | 16 | 5 | 2 | 16 × 32 |
| Convolution 3 | 32 | 5 | 2 | 32 × 16 |
| Convolution 4 | 32 | 3 | 1 | 32 × 16 |
| Mean and maximum over the length | | | | 64 |
| Dropout 0.2, then linear layer | | | | 1 |

Each convolution has a padding of half its kernel and is followed by batch normalisation and ReLU.

**GRU, layer by layer** (6,849 parameters)

| Layer | Setting | Output |
|---|---|---:|
| Input | One point at a time | 256 × 1 |
| GRU | 1 layer, 32 hidden units, bidirectional | 256 × 64 |
| Mean and maximum over the length | | 128 |
| Dropout 0.2, then linear layer | | 1 |

**Training**

| Setting | CNN | GRU |
|---|---|---|
| Highest learning rate | 0.006 | 0.01 |
| Epochs | 20 | 40 |
| Batch size | 64 | 64 |
| Optimiser | AdamW, weight decay 0.001 | AdamW, weight decay 0.001 |
| Learning rate schedule | One cycle: rises, then falls to almost zero | The same |
| Gradient clipping | None | 1.0 |
| Loss | Binary cross-entropy | Binary cross-entropy |
| Alarm | Probability of at least 0.5 | Probability of at least 0.5 |
| Random seed | 2137 | 2137 |

The CNN was chosen by cross-validation inside the published training set. The GRU's learning rate and epochs were chosen the same way, by 5-fold cross-validation, from 0.001, 0.003 and 0.01,
and from 20 and 40 epochs. Its other settings were fixed in advance, not searched. In the [GPU run](colab/README.md), the CNN went through the same search and
also used 0.01 and 40 epochs, so its settings there differ from this table.

The code is `CurveNetwork`, `RecurrentNetwork` and `train_network()` in [`src/detectors.py`](src/detectors.py).

### Does a GRU need resizing?

A GRU can read lists of any length, so resizing is a choice. To test it, the same GRU was trained on four versions of
the input. Each version got its own best learning rate and number of epochs, so the comparison is fair.

| What the GRU reads | Published split | Hours ahead | Months ahead | Random controls | Gap |
|---|---:|---:|---:|---:|---:|
| **256 points, normalised** (used in this project) | 0.98 | **0.99** | **0.96** | 0.97 | **0.01** |
| Original length, normalised | 0.98 | 0.98 | 0.90 | 0.96 | 0.07 |
| Original length, one reading per 5 seconds, normalised | 0.97 | 0.97 | 0.91 | 0.96 | 0.05 |
| Original length, **not** normalised per segment | 0.98* | 0.98 | **0.87** | 0.96 | **0.09** |

AUC-PR, mean of five random seeds. The controls are 30 random splits matched to *months ahead*; the gap is controls minus months ahead.
\* Median: one of the five training runs failed (0.64), and the mean with it is 0.91.

- **Resizing helps on later data.** Months ahead, its worst seed (0.951) beats the best seed of every other version (0.919).
- **Normalising helps too.** Without it, the GRU looks just as good on the published random split, but it loses the most on June.
  The random split hides the problem.
- **Equal sampling alone is not the explanation.** One reading per 5 seconds at the original length closes only a small part of the gap.
  So this test shows *that* resizing works here, not exactly why.
- **40 or 80 epochs makes no clear difference.** This test chose 80 epochs. The pipeline keeps 40, because in cross-validation both score 0.97.

**Where the GRU is still wrong.** Months ahead it misses 34 of 328 anomalies and raises 23 false alarms among 769 normal segments (average of the five seeds).
15 of those false alarms come from one light sensor, CADC0894. They are mostly segments in which it received very little light:
normalising then enlarges the noise until it looks like a real signal. That is the price of ignoring how strong a signal is.

The notebook and its results are in [`colab/`](colab/README.md). They come from a GPU and are not pinned by Nix. An earlier, smaller test with the
pinned software, but without separate tuning, gave the same order months ahead for the best and the worst version; it is in [`experiments/`](experiments/).

### Would a Transformer be better?

Not on this dataset. A tiny Transformer got the same 256 points, splits, random seeds and random controls as the GRU:

| Model | Published split | Hours ahead | Months ahead | Random controls | Gap |
|---|---:|---:|---:|---:|---:|
| **GRU** (6,849 parameters) | **0.98** | **0.99** | **0.96** | **0.97** | **0.01** |
| Tiny Transformer, trained here (10,209 parameters) | 0.97 | 0.98 | 0.92 | 0.96 | 0.04 |

AUC-PR, mean of five random seeds. The controls are 30 random splits matched to *months ahead*.

- **The GRU wins on every split.** Months ahead, its worst seed (0.951) beats the Transformer's best (0.932).
- **The Transformer misses more anomalies in June:** 78 of 328, against 34 for the GRU. False alarms are about equal (21 and 23).
- **Combining them does not help.** Of the 34 anomalies that the GRU misses, the Transformer misses 31 as well. The average of both models scores lower than the GRU alone.
- **Training from scratch is no better than a large pretrained model.** Chronos-3, trained by Amazon on other data, reaches 0.93 months ahead when a
  logistic regression learns from its description of each curve.

The Transformer cuts the curve into 31 half-overlapping patches of 16 points. It has one layer, width 32, 4 attention heads and dropout 0.2, and is trained for 80 epochs
with a highest learning rate of 0.001. Patch size, number of layers, learning rate and epochs were chosen from 24 combinations by the same cross-validation as for the GRU.
With only about 1,000 to 1,600 training segments, a likely reason for its lower score is that Transformers usually need more data. This was not tested.
Notebook and results: [`colab/`](colab/README.md).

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
│   ├── gru_inputs.ipynb         #   second notebook: what should the GRU read?
│   ├── gru_inputs.json          #   what it returned, unchanged
│   ├── transformer.ipynb        #   third notebook: a tiny Transformer against the GRU
│   ├── transformer.json         #   what it returned, unchanged
│   ├── make_table.py             #   turns the JSON file into results.csv
│   ├── results.csv               #   the table the report shows
│   └── README.md                 #   how the run was done
├── experiments/                  # a side test, run by hand
│   ├── gru_original_length.py    #   does the GRU need curves of equal length?
│   └── gru_original_length.csv   #   its 44 results
├── tests/
│   ├── python/                   #   tests of features, splits, detectors and the Colab table
│   ├── testthat/                 #   tests of the R functions
│   ├── test-pipeline.t           #   tests of the finished pipeline: steps, row counts, value ranges
│   └── fixtures/                 #   reference metrics made with scikit-learn
├── docs/
│   ├── make_figures.R            #   draws the three figures of this README
│   └── images/                   #   those three figures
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

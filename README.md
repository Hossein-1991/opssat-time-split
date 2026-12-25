# Do satellite anomaly detectors survive the future?

[![Test and build](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Hossein-1991/opssat-time-split/actions/workflows/pipeline.yml)

A satellite sends back thousands of sensor signals. A model can learn to spot the strange ones. Such models are usually tested on
data from the *same* time as their training data. In real life, they must work on data from *later*.

**The question of this project: does a model that learned in January and February still work in June?**

**The short answer:** models that use the 18 published features get much worse. Models that look at the shape of the signal hardly do.
The best one is a small neural network called a GRU.

This page explains everything step by step:
[1. The data](#1-the-data) · [2. Training and test](#2-training-and-test) · [3. From signal to model input](#3-from-signal-to-model-input) ·
[4. The models](#4-the-models) · [5. The pipeline](#5-the-pipeline) · [6. The results](#6-the-results) ·
[7. Extra experiments](#7-extra-experiments) · [8. Run it yourself](#8-run-it-yourself) · [Code map](#code-map)

## 1. The data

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
(The file also has a column called `label`. It says "anomaly" in every row, also for normal segments, so it is not used.)

**`data/dataset.csv` is a summary, made by the dataset's authors. One row is one segment**, so segment 104 has a single row:

| segment | channel | len | duration | n_peaks | skew | … | anomaly |
|---:|---|---:|---:|---:|---:|---|---:|
| 104 | CADC0872 | 175 | 174 | 2 | 0.06 | … | 1 |

That is why one file has 303,493 rows and the other only 2,123.

### When was it recorded?

In two periods, with nothing in between. This gap is what makes the project's question possible: does a detector that
learned from the first period still work in the second?

| Period | Segments | Anomalies | Seconds between readings |
|---|---:|---:|---|
| 4 January to 11 February 2022 | 1,026 | 106 (10%) | 5 on all channels |
| 1 to 2 June 2022 (about 15 hours) | 1,097 | 328 (30%) | 1 on five channels, 5 on two |

### Important: in June, most sensors were read more often

Look at the last column of the table above.

- **January and February:** every sensor was read once every **5 seconds**.
- **June:** five of the seven sensors were read once every **second**. That is 793 of the 1,097 June segments. The other two sensors stayed at 5 seconds.

So one minute of signal gives about 12 readings in winter, but about 60 in June. The signal is not longer, it was only read more often.
You can see this in the column `sampling` of `segments.csv`: it is 5 or 1.

This matters twice in section 3: it is one reason for [resizing](#how-a-signal-becomes-a-curve), and it needs [an extra check](#an-extra-check-was-june-only-read-more-often).

## 2. Training and test

A model first learns from segments whose label it can see. This is **training**. Then it gets segments that it has never seen, and we
compare its answers with the labels. This is the **test**. A **split** decides which segment is used for what.

![Training and test segments in time order for the published split, the two time splits and one random twin for each](docs/images/splits.png)

| Split | How it is made | Training (anomalies) | Test (anomalies) |
|---|---|---:|---:|
| **Published** | Random, by the dataset's authors | 1,594 (321) | 529 (113) |
| **Months ahead** | January and February for training, June for test | 1,026 (106) | 1,097 (328) |
| **Hours ahead** | Oldest 1,594 for training, newest 529 for test. The cut is on 2 June at 05:51 UTC | 1,594 (259) | 529 (175) |

Look at *published*: training and test segments are mixed in time. For 90% of the test segments, a training segment from the same sensor was recorded at most a minute away.
That makes the test easy. *Months ahead* is the honest test for our question.

### Why random twins?

Suppose *months ahead* scores lower than *published*. There are three possible reasons:

1. The test segments are from a **later time**.
2. The model had **less to learn from**: 1,026 training segments instead of 1,594, and 106 anomalies instead of 321.
3. The test set has **more anomalies**: 328 instead of 113. That changes the score too.

We could not tell which one it is. So each time split gets **random twins** (called *controls* in the code). A twin is mixed at random,
like the published split, but it has **exactly the same numbers as its time split**:

| Split | Mixed at random? | Training (anomalies) | Test (anomalies) |
|---|---|---:|---:|
| Published | yes | 1,594 (321) | 529 (113) |
| **Months ahead** | no, by time | **1,026 (106)** | **1,097 (328)** |
| Each twin of months ahead | yes | **1,026 (106)** | **1,097 (328)** |
| **Hours ahead** | no, by time | **1,594 (259)** | **529 (175)** |
| Each twin of hours ahead | yes | **1,594 (259)** | **529 (175)** |

Reasons 2 and 3 are now the same for a time split and its twins. **Only reason 1 is left: if the time split scores lower than its twins, time is the reason.**

It is like testing a medicine. You compare the patients with people of the same age and weight, not with just anyone.
Then a difference comes from the medicine and not from age.

- **The numbers match for every sensor too.** For example, sensor `CADC0872` has 131 anomalies. Months ahead puts the 53 from January and February
  into training. Each twin also puts 53 into training, but any 53, chosen at random.
- **Why 99 twins?** One random mix can be easy or hard just by luck. Between the 99 twins of a time split, only the random seed changes.
- **Why keep the published split?** The dataset's authors used it, so it lets us compare our scores with their paper. For the question about time, only the twins count.

In total: 1 published + 2 time splits + 2 × 99 twins = **201 splits**.

## 3. From signal to model input

Segments have very different lengths. The shortest are 1069 and 1074, with only **8 readings** each (one every 5 seconds, so 35 seconds).
The longest is 322, with **1,040 readings** (about 17 minutes). Half of all segments have 70 readings or fewer. Most models need an input of a fixed size, so each segment is first
brought into one of two forms:

![Segment 104 three times: its 175 raw readings, a list with some of its 18 features, and its curve of 256 normalised points](docs/images/forms.png)

| Form | What it is | What the model can see |
|---|---|---|
| **1. Features** | 18 numbers that describe the segment, such as its average and its number of peaks | How strong, how long, how wavy the signal is, but not the signal itself |
| **2. Curve** | The signal itself, as 256 evenly spaced and normalised points | The shape of the signal, but not how strong or how long it was |

The pipeline calculates both forms from `segments.csv`. The authors' own 18 features in `dataset.csv` are only used to check ours.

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

### How a signal becomes a curve

**First, two words: a *reading* is not a *point*.**

| | Reading | Point |
|---|---|---|
| **Where does it come from?** | The satellite **measured** it | We **calculated** it from the readings |
| **How many per segment?** | Different: from 8 to 1,040 | Always 256 |
| **Where is it?** | In `segments.csv` | In the curve that the CNN, the GRU and the straight line get |

![Two real segments. Segment 1069 has 8 readings, segment 322 has 1,040 readings. After resizing, both have 256 points and nearly the same shape as before](docs/images/points.png)

Orange is what the satellite measured. Blue is what we calculate from it.

- **Segment 1069 has only 8 readings**, one every 5 seconds. We draw straight lines between them and take 256 evenly spaced values from those lines.
  Between two readings there are now about 36 points. They look like more data, but they contain nothing new.
- **Segment 322 has 1,040 readings**, one every second. Here 256 points are fewer than the readings: about one point for every 4 seconds.
  Small details can get lost: the single high reading at about 290 seconds is gone in the blue curve.

So "256 points" never means that the satellite measured 256 times.

**1. Resizing to 256 points.**

The GRU gets only the values, one after the other. It does not get the times. That is a problem, because some sensors were read every
5 seconds and others every second.

Imagine one signal that lasts 10 seconds and rises from 2 to 8. We read it twice:

| How often it is read | What the GRU would get | After resizing to 5 points |
|---|---|---|
| Every 5 seconds, as in January | 3 numbers: `2, 4, 8` | `2, 3, 4, 6, 8` |
| Every second, as for most June segments | 11 numbers: `2, 2.4, 2.8, 3.2, 3.6, 4, 4.8, 5.6, 6.4, 7.2, 8` | `2, 3, 4, 6, 8` |

It is the same signal, but the GRU would get two different lists. In the first list the values seem to rise quickly, in the second slowly.
After resizing, both lists are the same.

How it works: we choose evenly spaced moments, here 0, 2.5, 5, 7.5 and 10 seconds, and take the value of the signal at each of them. If there is no
reading at a moment, we take the value on the straight line between its two neighbours. At 2.5 seconds, halfway between 2 and 4, that is 3.
The project does the same with 256 points instead of 5.

| Segments | Number | Effect |
|---|---:|---|
| Shorter than 256 readings | 1,748 | Points are filled in. This adds no new information. |
| Longer than 256 readings | 371 | Some detail is lost. A spike of a single reading can disappear. |
| Exactly 256 readings | 4 | Almost no change |

**Why 256?** There is nothing special about this exact number. It is a compromise:

- **Not too short:** 82% of the segments have 256 readings or fewer, so they lose almost nothing.
- **Not too long:** more points make the GRU slower.
- **A power of two** is a habit in deep learning, because layers often halve the length: in the CNN it goes 256 → 64 → 32 → 16.

A test afterwards, with cross-validation inside the published training set, shows that it is a reasonable choice:

| Points | 32 | 64 | 128 | **256** | 512 |
|---|---:|---:|---:|---:|---:|
| GRU, AUC-PR | 0.926 | 0.966 | 0.971 | **0.971** | 0.974 |
| CNN, AUC-PR | 0.897 | 0.920 | 0.945 | **0.960** | 0.965 |

With 32 points both models are clearly worse, and the CNN needs about 256 to do well. 512 points is only slightly better, but takes about twice as long. The script is in [`experiments/`](experiments/).

**2. Normalising.** Subtract the segment's own mean, then divide by its own standard deviation:

| | Before | After |
|---|---|---|
| Signal A | `10, 10, 10, 20, 10` | `-0.5, -0.5, -0.5, 2, -0.5` |
| Signal B | `1000, 1000, 1000, 2000, 1000` | `-0.5, -0.5, -0.5, 2, -0.5` |

Both signals are now the same. The GRU cannot know that one was around 10 and the other around 1000. What is left is the
pattern "flat, jump, back". This project calls that pattern the **shape**. How strong the signal was and how long it
lasted are no longer visible.

The code is `resample_curve()` in [`src/features.py`](src/features.py).

### Can the GRU also read the original lengths?

Yes. A GRU can read a list of any length, so for the GRU resizing is a choice. That is why **we tested both situations**, with the same GRU:

| What the GRU reads | Example: segment 1069 | Example: segment 322 | AUC-PR in June (higher is better) | Lost against random twins |
|---|---:|---:|---:|---:|
| **Resized** (used in this project) | 256 points | 256 points | **0.96** | **0.01** |
| **Original length** | 8 readings | 1,040 readings | 0.90 | 0.07 |

Both are normalised. The resized version is better in June, so the pipeline uses that one. This test ran on a GPU in Google Colab, outside the pipeline.
[Section 7](#does-a-gru-need-resizing) has the full table with two more versions.

### An extra check: was June only read more often?

**The problem.** As [section 1](#important-in-june-most-sensors-were-read-more-often) says, sensors were read every 5 seconds in winter, but most of them every second in June.
So if a model gets worse in June, there are two possible reasons:

- the signals of the satellite really changed, or
- the signals are the same, but they were **read more often**, and that confuses the model.

**The check.** We make June look as if it had been read like January: for sensors that were read every second, we keep one reading and throw away the next four.
This is called **thinning**. Then we train and test the models again and compare.

| | Readings of a 10-second signal | Segment 104 |
|---|---|---:|
| **Original** | `2, 2.4, 2.8, 3.2, 3.6, 4, 4.8, 5.6, 6.4, 7.2, 8` | 175 readings |
| **Thinned** | `2, 4, 8` | 35 readings |

Segments that were already read every 5 seconds do not change.

**Thinning is not resizing.** There is one dataset. Thinning is an optional step *before* everything else. Features and curves are then made in exactly the same way,
and a curve always has 256 points:

```mermaid
flowchart LR
  raw["segments.csv<br>all readings"] --> a["Original<br>104: 175 readings"]
  raw -->|"thinning"| b["Thinned<br>104: 35 readings"]
  a --> a1["18 features"]
  a -->|"resizing"| a2["Curve: 256 points"]
  b --> b1["18 features"]
  b -->|"resizing"| b2["Curve: 256 points"]
```

| | Thinning | Resizing |
|---|---|---|
| **Question** | Was June worse only because it was read more often? | How do we give the CNN and the GRU a list of fixed length? |
| **What it does** | Throws readings away | Makes 256 evenly spaced points |
| **Used for** | One extra check | Every curve, always |

**The answer.** This is the average AUC-PR of the four models that learn from the 18 published features:

| | June | Random twins | Lost |
|---|---:|---:|---:|
| Original readings | 0.74 | 0.94 | 0.20 |
| Thinned readings | 0.80 | 0.94 | 0.13 |

With thinned readings the models lose less, but they still lose a lot. So reading more often is **one part** of the reason, not all of it.

**You can forget thinning for the rest of this page:** all other results use the original readings, unless they say otherwise. The GRU was only run with those, because it is slow.
In the code, the original readings are called `as_sampled` and the thinned ones `harmonised`.

## 4. The models

Every model gets one segment. **Every model returns both** a **score** (a number: how suspicious is this segment?) and an **alarm** (yes or no).
There are nine:

| Model | Input | How it works, in plain words |
|---|---|---|
| **Logistic regression** | 18 features | Multiplies each feature by a weight and adds everything up. The simplest model that learns. |
| **Random forest** | 18 features | 200 decision trees vote. Each tree asks a series of yes/no questions, such as "are there more than 3 peaks?" |
| **XGBoost** | 18 features | Many small trees, one after the other. Each new tree corrects the mistakes of the trees before it. |
| **Neural network** | 18 features | Two layers of 64 and 32 units mix the features into new ones. The answer is the average of three such networks. |
| **Isolation forest** | 18 features | Never sees the labels. It looks for segments that are easy to separate from all others. |
| **XGBoost, normalised** | 18 features of the normalised curve | The same XGBoost, but the features are calculated after normalising. It shows what normalising alone does. |
| **CNN** | Curve | Small windows slide along the curve and look for local patterns, such as a jump. |
| **GRU** | Curve | Reads the curve point by point and remembers what came before. **The best model.** |
| **Straight line** | Curve | No learning at all. It continues the curve with a straight line and measures how wrong the line is. The simple baseline. |

**The score is not always a probability.** This is the only difference in what the models return:

| | Seven models that learn from labels | Straight line | Isolation forest |
|---|---|---|---|
| **Score** | A probability from 0 to 1 | The size of its largest error, from 0 upwards | How unusual the segment is |
| **Alarm, if** | the probability is at least 0.5 | the score is higher than 80% of the scores in the training set | the same |
| **Example:** segment 104 | GRU: 0.998 → alarm | 3.30, limit 0.27 → alarm | 0.48 → alarm |

<details>
<summary>Exact layers, sizes and training settings of the CNN and the GRU</summary>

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

</details>

### How the straight line works

**It is not trained.** It is a simple rule: *"a normal signal goes on more or less as before"*.

1. Take 8 neighbouring points and draw a straight line through them.
2. Continue that line for the next 16 points. This is the prediction.
3. Compare it with the real 16 points. The average distance is the error.
4. Move along the curve and repeat, forwards and backwards.
5. **The largest error is the score.**

A small example with 4 points instead of 8. The points are `2, 4, 6, 8`, so the line predicts `10, 12`:

| What really comes next | Error | Meaning |
|---|---:|---|
| `10, 12` | 0 | The signal goes on as before |
| `0, 0` | 11 | The signal suddenly dropped |

**When is it an alarm?** The training data is used for one thing only: to find the limit. We calculate the score of all training segments and take the value that
80% of them stay below. Their labels are not used. For *months ahead* this limit is 0.27.

| Segment | What it is | Score | Alarm? |
|---|---|---:|---|
| 122 | Normal | 0.15 | No, correct |
| 104 | Anomaly, drops to zero | 3.30 | Yes, correct |
| 1665 | Normal | 0.30 | **Yes, a false alarm** |

The last row shows its weakness. In June this limit is too low: the straight line finds 320 of the 328 anomalies, but also raises 343 false alarms.
The *order* of the scores is good (AUC-PR 0.91), but the *alarms* are not (F1 0.65).

## 5. The pipeline

A pipeline is a chain of steps. Each step takes a table, does one job and gives a new table to the next step. You start it with one command, and at the end you get the report.

This pipeline has **4 stages**:

```mermaid
flowchart LR
  a["<b>1. Prepare</b><br>signals become<br>model inputs<br><i>Python</i>"] --> b["<b>2. Predict</b><br>nine models<br>give their answers<br><i>Python</i>"] --> c["<b>3. Judge</b><br>how good are<br>the answers?<br><i>R</i>"] --> d["<b>4. Report</b><br>text, tables<br>and figures<br><i>R</i>"]

  classDef py fill:#dbeafc,stroke:#257de0,color:#191919
  classDef r fill:#fde6da,stroke:#f47230,color:#191919
  class a,b py
  class c,d r
```

> **Why is R used here? Because the course requires it.** The pipeline must use at least two languages that exchange data, for example Python + R.
> The task itself does not need R: Python alone could do all of it. Nix does not count, because it only installs the software and never works on the data.
>
> So the work is split in a simple way: **Python makes the predictions, R judges them**. R was chosen because statistics and figures are its strength.

Let us follow **segment 104** (the one that drops to zero) through all four.

### Stage 1: Prepare

**Job:** turn the raw readings into something a model can use, and decide which segments are for training.

The 175 readings of segment 104 become one row of features and one row with 256 points:

| Table | Row of segment 104 |
|---|---|
| `features` | `len` 175, `duration` 174, `n_peaks` 2, and 15 more |
| `curves` | -1.42, ..., 0.19, ..., -1.47 (256 numbers) |

The table `splits` says for each of the 201 splits where the segment goes. Two of them as an example:

| split | segment | used for |
|---|---:|---|
| published | 104 | test |
| months ahead | 104 | test, because it was recorded in June |

This stage also checks that our 18 features agree with the ones the authors published. (That small check is written in R.)

### Stage 2: Predict

**Job:** train each model on the training segments, then let it answer for the test segments. This is repeated for every split, because each split has other training segments.

The result is one long table. These are the rows for segment 104 in *months ahead*:

| model | split | segment | score | alarm |
|---|---|---:|---:|---|
| Logistic regression | months ahead | 104 | 0.63 | yes |
| XGBoost | months ahead | 104 | 0.86 | yes |
| GRU | months ahead | 104 | 0.998 | yes |

The models do not see the correct answers of the test segments.

### Stage 3: Judge

**Job:** compare the answers with the true labels. Segment 104 is an anomaly, so all three alarms are correct.

Doing this for all test segments gives one AUC-PR per model and split. Then *months ahead* is compared with its random twins:

| model | months ahead | average of its twins | lost |
|---|---:|---:|---:|
| XGBoost | 0.75 | 0.94 | 0.19 |
| GRU | 0.96 | 0.97 | 0.01 |

This stage also looks for the reason: which features changed the most between winter and June?

### Stage 4: Report

**Job:** first check, then write.

1. **Check:** the 12 main conclusions of the report are tested against the new numbers, for example *"the GRU has the best AUC-PR"*. If one is not true, everything stops and no report is written.
2. **Write:** the tables and figures are put into `report.html`.

### What one step looks like in the code

The stages are divided into 31 small steps. This is the step that makes the splits, copied from [`src/pipeline.t`](src/pipeline.t):

```
splits = pyn(
  command = <{ build_splits(features, cutoff="2022-03-01", n_controls=99, seed=2137) }>,
  functions = ["src/splits.py"],
  deserializer = ^ipc,
  serializer = ^ipc
)
```

| Line | Meaning |
|---|---|
| `splits = pyn(` | A step called `splits`, written in Python. `rn` would be R |
| `command` | The function to run. It uses `features`, so T knows that the step `features` must run first |
| `functions` | The file that contains this function |
| `deserializer`, `serializer` | How tables are read and saved: as Apache Arrow (`^ipc`), a file format that both Python and R can read |

All other steps look the same. The real work is in ordinary Python and R functions.

### Why not just one long script?

- **It saves time.** Finished steps are saved, so running it again without changes takes seconds. (T uses the whole folder as input, so changing any file runs everything again.)
- **It cannot get mixed up.** T runs the steps in the right order, and the report always uses the newest numbers.
- **It gives the same result on every computer.** Nix installs the exact software versions listed in `flake.lock`.

<details>
<summary>More detail: the four stages in nine parts, with their files</summary>

Parts 1 to 4 belong to stage 1, part 5 to stage 2, parts 6 and 7 to stage 3, parts 8 and 9 to stage 4.

| Part | What goes in | What happens | What comes out | Code |
|---|---|---|---|---|
| **1. Read** | Two CSV files, and the results of the GPU run | They are loaded | Three tables | `pipeline.t` |
| **2. Features and curves** | 303,493 readings | Each segment becomes 18 features and a curve of 256 points, for both versions of the readings | One row per segment: 2,123 rows | `features.py` |
| **3. Check** | Our features and the authors' | They are compared, segment by segment | How many differ | `audit.R` |
| **4. Splits** | The time and label of each segment | 1 published split, 2 time splits and 198 random twins are made | One row per segment and split | `splits.py` |
| **5. Models** | Features or curves, and the splits | Each model is trained and tested again for every split | One score and one alarm per tested segment | `detectors.py` |
| **6. Scores** | All alarms and the true labels | F1 and AUC-PR are calculated, and time splits are compared with their twins | The result tables | `metrics.R`, `compare.R` |
| **7. Why** | Features and splits | How far did each feature move? How close in time are training and test? | Explanations for the drop | `context.R` |
| **8. Conclusions** | The result tables | 12 sentences of the report are tested. **If one is no longer true, the build stops** | A list of true conclusions | `claims.R` |
| **9. Report** | Everything above | Text, tables and figures are put together | `report.html` | `report.qmd`, `plots.R` |

</details>

<details>
<summary>All 31 steps in one diagram</summary>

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

The GRU needs about two minutes per training on a normal processor. It therefore has 10 twins instead of 99.

</details>

## 6. The results

Two scores are used. Both go from 0 to 1, and higher is better.

- **AUC-PR:** sort all test segments from most to least suspicious. Are the real anomalies at the top? 1 means perfect. Guessing at random would reach
  about 0.30 in June, because 30% of the segments are anomalies.
- **F1:** looks at the alarms. It is only high if most anomalies are found *and* most alarms are real.

| Model | AUC-PR in June | AUC-PR of its twins | Lost because of time | F1 in June | F1 on the published split |
|---|---:|---:|---:|---:|---:|
| **GRU** | **0.96** | **0.97** | **0.01** | **0.89** | **0.95** |
| CNN | 0.94 | 0.96 | 0.02 | 0.84 | 0.91 |
| XGBoost, normalised | 0.93 | 0.96 | 0.03 | 0.78 | 0.94 |
| Straight line | 0.91 | 0.93 | 0.02 | 0.65 | 0.89 |
| Random forest | 0.85 | 0.95 | 0.10 | 0.70 | 0.92 |
| XGBoost | 0.75 | 0.94 | 0.19 | 0.69 | 0.92 |
| Neural network | 0.72 | 0.96 | 0.24 | 0.77 | 0.94 |
| Logistic regression | 0.65 | 0.91 | 0.26 | 0.67 | 0.78 |
| Isolation forest | 0.26 | 0.33 | 0.07 | 0.40 | 0.30 |

"In June" is the *months ahead* split, with the original readings. The GRU has 10 twins, all others have 99.
A loss of 0.02 or less says little: even the straight line loses that much, although it learns nothing. The June segments are simply a little harder for it.

**What this means:**

1. **The published test looks too good.** There, the neural network on features has an F1 of 0.94. In June it falls to 0.77.
2. **The features are the main problem, not the models.** Between February and June the signals changed in length, strength and sampling rate. The features carry those changes into the model.
3. **Normalising fixes most of it.** XGBoost goes from 0.75 to 0.93 without any other change.
4. **The GRU is the best model.** Its F1 on the published split is close to the best model in the paper (0.946). Over five random seeds on a GPU it ranges from 0.92 to 0.95.
5. **A simple straight line is hard to beat.** It ranks June segments better than every model that uses the published features. But its alarm level does not fit June, so its F1 is low.
6. **Hours ahead is easy.** Within June, the four learning models on published features lose almost nothing: 0.96 against 0.97 for their twins.

### Where the GRU is still wrong

Months ahead it misses 34 of 328 anomalies and raises 23 false alarms among 769 normal segments (five training runs on a GPU, averaged).
15 of those false alarms come from one light sensor, CADC0894. They are mostly segments in which it received very little light:
normalising then enlarges the noise until it looks like a real signal. That is the price of ignoring how strong a signal is.

## 7. Extra experiments

These ran outside the pipeline, mostly on a GPU in Google Colab. Their software is not pinned by Nix, so they support the main result but are not part of it.
A first run compared the GRU with an LSTM and with Chronos-3, a large model trained by Amazon; see [`colab/`](colab/README.md).

### Does a GRU need resizing?

A GRU can read lists of any length, so resizing is a choice. To test it, the same GRU was trained on four versions of
the input. Each version got its own best learning rate and number of epochs, so the comparison is fair.

| What the GRU reads | Published split | Hours ahead | Months ahead | Random twins | Gap |
|---|---:|---:|---:|---:|---:|
| **256 points, normalised** (used in this project) | 0.98 | **0.99** | **0.96** | 0.97 | **0.01** |
| Original length, normalised | 0.98 | 0.98 | 0.90 | 0.96 | 0.07 |
| Original length, one reading per 5 seconds, normalised | 0.97 | 0.97 | 0.91 | 0.96 | 0.05 |
| Original length, **not** normalised per segment | 0.98* | 0.98 | **0.87** | 0.96 | **0.09** |

AUC-PR, mean of five random seeds. The twins are 30 random splits matched to *months ahead*; the gap is twins minus months ahead.
\* Median: one of the five training runs failed (0.64), and the mean with it is 0.91.

- **Resizing helps on later data.** Months ahead, its worst seed (0.951) beats the best seed of every other version (0.919).
- **Normalising helps too.** Without it, the GRU looks just as good on the published random split, but it loses the most on June.
  The random split hides the problem.
- **Equal sampling alone is not the explanation.** One reading per 5 seconds at the original length closes only a small part of the gap.
  So this test shows *that* resizing works here, not exactly why.
- **40 or 80 epochs makes no clear difference.** This test chose 80 epochs. The pipeline keeps 40, because in cross-validation both score 0.97.

The notebook and its results are in [`colab/`](colab/README.md). They come from a GPU and are not pinned by Nix. An earlier, smaller test with the
pinned software, but without separate tuning, gave the same order months ahead for the best and the worst version; it is in [`experiments/`](experiments/).

### Would a Transformer be better?

Not on this dataset. A tiny Transformer got the same 256 points, splits, random seeds and random twins as the GRU:

| Model | Published split | Hours ahead | Months ahead | Random twins | Gap |
|---|---:|---:|---:|---:|---:|
| **GRU** (6,849 parameters) | **0.98** | **0.99** | **0.96** | **0.97** | **0.01** |
| Tiny Transformer, trained here (10,209 parameters) | 0.97 | 0.98 | 0.92 | 0.96 | 0.04 |

AUC-PR, mean of five random seeds. The twins are 30 random splits matched to *months ahead*.

- **The GRU wins on every split.** Months ahead, its worst seed (0.951) beats the Transformer's best (0.932).
- **The Transformer misses more anomalies in June:** 78 of 328, against 34 for the GRU. False alarms are about equal (21 and 23).
- **Combining them does not help.** Of the 34 anomalies that the GRU misses, the Transformer misses 31 as well. The average of both models scores lower than the GRU alone.
- **Training from scratch is no better than a large pretrained model.** Chronos-3, trained by Amazon on other data, reaches 0.93 months ahead when a
  logistic regression learns from its description of each curve.

The Transformer cuts the curve into 31 half-overlapping patches of 16 points. It has one layer, width 32, 4 attention heads and dropout 0.2, and is trained for 80 epochs
with a highest learning rate of 0.001. Patch size, number of layers, learning rate and epochs were chosen from 24 combinations by the same cross-validation as for the GRU.
With only about 1,000 to 1,600 training segments, a likely reason for its lower score is that Transformers usually need more data. This was not tested.
Notebook and results: [`colab/`](colab/README.md).

## 8. Run it yourself

### See the results in one command

You only need [Docker](https://docs.docker.com/get-docker/). The image holds the finished pipeline: environment, results
and report. Nothing is trained again.

```bash
docker run --rm -v "$(pwd)/output:/output" ghcr.io/hossein-1991/opssat-time-split
```

Then open `output/artifact/report.html`. GitHub builds this image from scratch, with Nix inside, after every
successful check of the main branch.

### Build everything from the beginning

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
- conservation laws, such as equal counts per channel and class in every twin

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
│   ├── gru_inputs.ipynb          #   second notebook: what should the GRU read?
│   ├── gru_inputs.json           #   what it returned, unchanged
│   ├── transformer.ipynb         #   third notebook: a tiny Transformer against the GRU
│   ├── transformer.json          #   what it returned, unchanged
│   ├── make_table.py             #   turns the JSON file into results.csv
│   ├── results.csv               #   the table the report shows
│   └── README.md                 #   how the run was done
├── experiments/                  # two side tests, run by hand
│   ├── gru_original_length.py    #   does the GRU need curves of equal length?
│   ├── gru_original_length.csv   #   its 44 results
│   ├── curve_length.py           #   how many points should a curve have?
│   └── curve_length.csv          #   its results
├── tests/
│   ├── python/                   #   tests of features, splits, detectors and the Colab table
│   ├── testthat/                 #   tests of the R functions
│   ├── test-pipeline.t           #   tests of the finished pipeline: steps, row counts, value ranges
│   └── fixtures/                 #   reference metrics made with scikit-learn
├── docs/
│   ├── make_figures.R            #   draws the four figures of this README
│   └── images/                   #   those four figures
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

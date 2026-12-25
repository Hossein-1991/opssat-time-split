# All scores of the pipeline

These tables are copied from the finished pipeline by [`docs/make_results.R`](../docs/make_results.R). Do not edit them by hand.

| File | One row is | Columns |
|---|---|---|
| [`twins_auc_pr.csv`](twins_auc_pr.csv) | one model, one version of the readings, one time split | score of the time split, then mean, lowest and highest twin, then **all 99 twins**: `twin_01` to `twin_99` |
| [`twins_f1.csv`](twins_f1.csv) | the same, with F1 instead of AUC-PR | the same |
| [`real_splits.csv`](real_splits.csv) | one model on a split that is not a twin: published, months ahead or hours ahead | found and missed anomalies, false alarms, AUC-PR, AUC-ROC, F1, precision, recall, MCC |

`original` means all readings, `thinned` means one reading per 5 seconds. The GRU has only 10 twins, only for months ahead and only with the original
readings, because it is slow. Its other cells are empty.

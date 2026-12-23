# GPU experiment on Google Colab

These results came from one run on a Colab GPU. They compare three networks with 99 matched controls each, and
test **Chronos-3**, a time series model that was trained on other data by Amazon.

| File | What it is |
|---|---|
| `opssat_rnn_and_zero_shot.ipynb` | The notebook. It uses this repository's own code for curves and splits. |
| `colab_results.json` | What the notebook returned, unchanged. |
| `results.csv` | The same numbers as a table, made by `make_table.py`. The pipeline reads this file. |

**This part is not reproducible in the strict sense of the pipeline.** Colab's package versions change over time and
are not pinned by Nix. It is evidence next to the pipeline. The most important result, the GRU, is therefore trained
again inside the pipeline, with 10 matched controls instead of 99 because it runs on a CPU.

How settings were chosen: learning rate (0.001, 0.003 or 0.01) and epochs (20 or 40) by 5-fold cross-validation
inside the published training set. All three networks picked 0.01 and 40, the edge of the grid, so more tuning
might still help a little. Time splits show the mean of five random seeds.

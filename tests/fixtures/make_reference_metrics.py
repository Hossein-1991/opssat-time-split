"""Regenerate reference_metrics.csv with scikit-learn (the trusted reference).

Run by hand only:  python tests/fixtures/make_reference_metrics.py
The R metrics in src/metrics.R are tested against these numbers.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

HERE = Path(__file__).parent
generator = np.random.default_rng(2022)
cases, expected = [], []
for case, (n, digits) in enumerate([(50, 6), (200, 1), (529, 2)]):
    truth = (generator.random(n) < 0.25).astype(int)
    # Few digits create many tied scores: the hard case for ranking metrics.
    score = np.round(np.clip(0.35 * truth + generator.random(n) * 0.65, 0, 1), digits)
    flag = (score >= 0.5).astype(int)
    cases.append(pd.DataFrame({"case": case, "truth": truth, "score": score, "flag": flag}))
    expected.append({
        "case": case,
        "f1": metrics.f1_score(truth, flag),
        "precision": metrics.precision_score(truth, flag),
        "recall": metrics.recall_score(truth, flag),
        "mcc": metrics.matthews_corrcoef(truth, flag),
        "auc_pr": metrics.average_precision_score(truth, score),
        "auc_roc": metrics.roc_auc_score(truth, score),
    })
pd.concat(cases).to_csv(HERE / "metric_cases.csv", index=False)
pd.DataFrame(expected).to_csv(HERE / "reference_metrics.csv", index=False)

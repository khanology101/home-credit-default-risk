"""Build the deployed model (model C) and its artifacts from the raw Kaggle CSV.

Run from the repo root with data/raw/application_train.csv present:

    python scripts/build_artifacts.py

Model C uses only what the Scorer collects (minus protected attributes) plus ratios computed
from it, with missing values left as missing (XGBoost handles them natively). It was chosen over
the original model and an all-features variant in scripts/retrain_experiment.py; settings come
from that experiment's validation-only tuning (depth 3, min_child_weight 1).

Writes (small text files, committed; they must stay consistent, see tests/test_artifacts.py):
    models/xgboost_champion.json   XGBoost model (native JSON format)
    models/categories.json         label -> code maps for the model's categorical inputs
    models/feature_defaults.json   training medians / modes (form prefill only; never used to
                                   fill a missing input for this model)
    models/metrics.json            hold-out metrics, band table, input rules and the model hash

The portfolio optimization is separate (it uses applicant-level rows and stays local).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import (C_FEATURES, C_INPUTS, DERIVED_FROM_PROTECTED, PROTECTED,  # noqa: E402
                      RANDOM_STATE, REQUIRED_MAX_MISSING, engineer, split)

MODELS = ROOT / "models"
BANDS = ["AUTO-APPROVE", "MANUAL REVIEW", "SENIOR REVIEW", "DECLINED"]
PARAMS = dict(max_depth=3, min_child_weight=1, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              n_estimators=4000, early_stopping_rounds=100, eval_metric="logloss",
              random_state=RANDOM_STATE, n_jobs=-1)


def decision_band(p):
    return np.select([p < 0.10, p < 0.25, p < 0.35], [0, 1, 2], 3)


def main():
    raw = pd.read_csv(ROOT / "data/raw/application_train.csv")
    y = raw["TARGET"].values
    X, cats = engineer(raw)
    X = X[C_FEATURES]
    i_train, i_test, i_fit, i_val = split(y)

    model = xgb.XGBClassifier(**PARAMS)
    model.fit(X.iloc[i_fit], y[i_fit], eval_set=[(X.iloc[i_val], y[i_val])], verbose=False)
    model_path = MODELS / "xgboost_champion.json"
    model.save_model(model_path)
    print(f"trees: {model.best_iteration + 1} (best iteration on validation log-loss)")

    # ---- hold-out metrics (test set used once, here)
    yt = y[i_test]
    p = model.predict_proba(X.iloc[i_test])[:, 1]
    fpr, tpr, _ = roc_curve(yt, p)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    ece = sum((q == b).mean() * abs(p[q == b].mean() - yt[q == b].mean()) for b in np.unique(q))
    b = decision_band(p)

    # ---- input rules from training-data missing rates
    tr = X.iloc[i_train]
    missing = {f: float(tr[f].isna().mean()) for f in C_INPUTS}
    categorical = [f for f in C_FEATURES if f in cats]

    metrics = {
        "model": "C: Scorer inputs + computed ratios, no protected attributes, native missing values",
        "native_missing": True,
        "features": C_FEATURES,
        "inputs": C_INPUTS,
        "required_inputs": [f for f in C_INPUTS if missing[f] < REQUIRED_MAX_MISSING],
        "optional_inputs": [f for f in C_INPUTS if missing[f] >= REQUIRED_MAX_MISSING],
        "training_missing_rate": {f: round(v, 5) for f, v in missing.items()},
        "removed_features": PROTECTED + DERIVED_FROM_PROTECTED,
        "params": {k: v for k, v in PARAMS.items() if k not in ("n_jobs",)},
        "n_features": len(C_FEATURES),
        "n_trees": int(model.best_iteration) + 1,
        "test_size": int(len(yt)),
        "auc_roc": round(roc_auc_score(yt, p), 4),
        "gini": round(2 * roc_auc_score(yt, p) - 1, 4),
        "ks": round(float(np.max(tpr - fpr)), 4),
        "pr_auc": round(average_precision_score(yt, p), 4),
        "brier": round(brier_score_loss(yt, p), 4),
        "ece": round(float(ece), 4),
        "mean_predicted_pd": round(float(p.mean()), 4),
        "actual_default_rate": round(float(yt.mean()), 4),
        "decision_bands": {BANDS[i]: {"share": round(float((b == i).mean()), 4),
                                      "mean_predicted_pd": round(float(p[b == i].mean()), 4),
                                      "actual_default_rate": round(float(yt[b == i].mean()), 4)}
                           for i in range(4)},
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODELS / "categories.json").write_text(json.dumps({f: cats[f] for f in categorical}, indent=2))
    defaults = {}
    for f in C_FEATURES:
        s = tr[f].dropna()
        defaults[f] = float(s.mode().iloc[0]) if f in categorical else float(s.median())
    (MODELS / "feature_defaults.json").write_text(json.dumps(defaults, indent=2))
    print(json.dumps({k: metrics[k] for k in ("auc_roc", "pr_auc", "ks", "brier", "ece", "mean_predicted_pd",
                                              "actual_default_rate", "required_inputs", "optional_inputs")}, indent=2))


if __name__ == "__main__":
    main()

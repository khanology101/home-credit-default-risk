"""Build every artifact the deployed app needs, from the processed dataset.

Run from the repo root after notebooks 01-02 have produced
data/processed/application_processed.csv:

    python scripts/build_artifacts.py

Writes (all small text files, committed to git so the app never needs the 150 MB CSV):
    models/xgboost_champion.json   XGBoost model (native JSON format)
    models/feature_defaults.json   per-feature fill values for inputs the user doesn't give
    models/categories.json         label-encoding maps for categorical features
    models/metrics.json            hold-out metrics + decision-band calibration table
    data/portfolio/approved_loans.csv, rejected_loans.csv   CPLEX portfolio optimization

Fixes over the original notebooks 04/06:
  * SK_ID_CURR (applicant ID) is no longer a model feature.
  * No scale_pos_weight: the model is trained on the true class balance so its outputs
    are usable as probabilities of default, which the 10/25/35% policy bands require.
  * Early stopping uses a validation split carved from training data, not the test set.
"""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
PROCESSED = "data/processed/application_processed.csv"
RAW = "data/raw/application_train.csv"
os.makedirs("models", exist_ok=True)
os.makedirs("data/portfolio", exist_ok=True)

# Categorical columns, label-encoded in notebook 02 with LabelEncoder (alphabetical codes,
# missing values encoded as the string "MISSING").
CATEGORICAL = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START",
    "ORGANIZATION_TYPE",
]


def decision_band(p):
    return np.select([p < 0.10, p < 0.25, p < 0.35], ["AUTO-APPROVE", "MANUAL REVIEW",
                     "SENIOR REVIEW"], "DECLINED")


# ---------------------------------------------------------------- data
df = pd.read_csv(PROCESSED)
X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]
X.columns = [str(c).replace("[", "").replace("]", "").replace("<", "") for c in X.columns]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=RANDOM_STATE, stratify=y_train)

# ---------------------------------------------------------------- model
model = xgb.XGBClassifier(
    n_estimators=2000, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="logloss", early_stopping_rounds=50,
    random_state=RANDOM_STATE, n_jobs=-1,
)
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(f"Best iteration: {model.best_iteration}")
model.save_model("models/xgboost_champion.json")

# ---------------------------------------------------------------- metrics
p = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, p)
fpr, tpr, _ = roc_curve(y_test, p)
bands = pd.DataFrame({"band": decision_band(p), "y": y_test.values, "p": p})
band_table = (bands.groupby("band")
              .agg(share=("y", "size"), mean_predicted_pd=("p", "mean"),
                   actual_default_rate=("y", "mean"))
              .reindex(["AUTO-APPROVE", "MANUAL REVIEW", "SENIOR REVIEW", "DECLINED"])
              .fillna(0))
band_table["share"] = band_table["share"] / len(bands)

metrics = {
    "auc_roc": round(auc, 4),
    "gini": round(2 * auc - 1, 4),
    "ks": round(float(np.max(tpr - fpr)), 4),
    "pr_auc": round(average_precision_score(y_test, p), 4),
    "brier": round(brier_score_loss(y_test, p), 4),
    "mean_predicted_pd": round(float(p.mean()), 4),
    "actual_default_rate": round(float(y_test.mean()), 4),
    "n_features": X.shape[1],
    "n_trees": int(model.best_iteration) + 1,
    "test_size": int(len(y_test)),
    "decision_bands": {b: {k: round(float(v), 4) for k, v in row.items()}
                       for b, row in band_table.iterrows()},
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))

# ---------------------------------------------------------------- input defaults
# Median of each numeric feature on the training split; mode for categorical codes and
# 0/1 flags. These stand in for anything the user doesn't enter, instead of zeros.
defaults = {}
for col in X_train.columns:
    s = X_train[col]
    is_flag = set(s.unique()) <= {0, 1}
    if col in CATEGORICAL or is_flag:
        defaults[col] = float(s.mode().iloc[0])
    else:
        defaults[col] = float(s.median())
with open("models/feature_defaults.json", "w") as f:
    json.dump(defaults, f, indent=2)

# ---------------------------------------------------------------- categories
raw = pd.read_csv(RAW, usecols=CATEGORICAL)
categories = {}
for col in CATEGORICAL:
    labels = sorted(raw[col].fillna("MISSING").unique())
    categories[col] = {label: i for i, label in enumerate(labels)}
with open("models/categories.json", "w") as f:
    json.dump(categories, f, indent=2)

# ---------------------------------------------------------------- portfolio (notebook 06)
from docplex.mp.model import Model  # noqa: E402

portfolio = pd.DataFrame({
    "applicant_id": range(len(X_test)),
    "default_prob": p,
    "repay_prob": 1 - p,
    "loan_amount": X_test["AMT_CREDIT"].values,
    "loan_term": X_test["LOAN_TERM_MONTHS"].values.clip(6, 360),
    "income": X_test["AMT_INCOME_TOTAL"].values,
})
ANNUAL_RATE, LGD = 0.12, 0.60
portfolio["monthly_rate"] = ANNUAL_RATE / 12
portfolio["expected_return"] = (portfolio["repay_prob"] * portfolio["loan_amount"]
                                * portfolio["monthly_rate"] * portfolio["loan_term"])
portfolio["expected_loss"] = portfolio["default_prob"] * portfolio["loan_amount"] * LGD
portfolio["risk_adj_return"] = portfolio["expected_return"] - portfolio["expected_loss"]
portfolio = portfolio[portfolio["risk_adj_return"] > 0].reset_index(drop=True)

N, BUDGET, MAX_SINGLE, MAX_PD, MIN_SIZE = 500, 10_000_000, 0.10, 0.35, 20
subset = portfolio.sample(N, random_state=RANDOM_STATE).reset_index(drop=True)

mdl = Model(name="CreditPortfolioOptimization")
x = mdl.binary_var_list(N, name="approve")
mdl.maximize(mdl.sum(x[i] * subset.loc[i, "risk_adj_return"] for i in range(N)))
mdl.add_constraint(mdl.sum(x[i] * subset.loc[i, "loan_amount"] for i in range(N)) <= BUDGET)
for i in range(N):
    # Concentration limit and the policy's 35% decline threshold, as variable fixings
    if subset.loc[i, "loan_amount"] > MAX_SINGLE * BUDGET or subset.loc[i, "default_prob"] > MAX_PD:
        mdl.add_constraint(x[i] == 0)
mdl.add_constraint(mdl.sum(x) >= MIN_SIZE)
sol = mdl.solve(log_output=False)
if not sol:
    raise SystemExit("Portfolio optimization found no solution")

chosen = [i for i in range(N) if x[i].solution_value > 0.5]
approved = subset.loc[chosen]
rejected = subset.drop(index=chosen)
approved.to_csv("data/portfolio/approved_loans.csv", index=False)
rejected.to_csv("data/portfolio/rejected_loans.csv", index=False)
print(f"Portfolio: {len(approved)} approved / {N}, "
      f"${approved['loan_amount'].sum():,.0f} deployed, "
      f"return on capital {approved['risk_adj_return'].sum() / approved['loan_amount'].sum():.2%}, "
      f"avg PD {approved['default_prob'].mean():.2%}")

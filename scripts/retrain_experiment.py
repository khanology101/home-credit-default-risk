"""Retraining experiment: current model (A) vs no protected attributes (B) vs UI inputs only (C).

    python scripts/retrain_experiment.py        (from the repo root; needs data/raw and data/processed)

Read-only with respect to the deployed artifacts: candidate models and the report go to
models/candidates/. Nothing in models/*.json is replaced.

Protocol
  * Same split as the deployed model: 80/20 train/test (random_state=42, stratified), then
    90/10 fit/validation inside train. Hyperparameters are chosen on validation log-loss only;
    the test set is used once, for the final comparison.
  * B and C are built from the raw CSV with missing values left as NaN (XGBoost handles them
    natively). The logistic-regression baseline's imputer is fit on the fit split only.
  * Protected attributes are used for the fairness audit only, never as model inputs in B or C.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["LLM_BACKEND"] = "none"  # importing api.core must not load an LLM
from api import core  # noqa: E402  (model A and its UI input path)
sys.path.insert(0, str(ROOT / "scripts"))
from features import C_FEATURES, DERIVED_FROM_PROTECTED, PROTECTED, engineer  # noqa: E402

OUT = ROOT / "models" / "candidates"
OUT.mkdir(parents=True, exist_ok=True)
RS = 42
BANDS = ["AUTO-APPROVE", "MANUAL REVIEW", "SENIOR REVIEW", "DECLINED"]

UI_FIELDS_C = C_FEATURES  # Scorer inputs minus protected fields, plus ratios
# Current Scorer fields (as model A's UI path uses them)
UI_FIELDS_A = UI_FIELDS_C[:8] + ["AGE_YEARS", "CNT_FAM_MEMBERS", "CNT_CHILDREN", "NAME_FAMILY_STATUS"] + \
    UI_FIELDS_C[8:15] + ["HAS_CAR"]


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ metrics
def band(p):
    return np.select([p < .10, p < .25, p < .35], [0, 1, 2], 3)


def metrics(y, p) -> dict:
    y = np.asarray(y); p = np.asarray(p)
    fpr, tpr, _ = roc_curve(y, p)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    ece = sum((q == b).mean() * abs(p[q == b].mean() - y[q == b].mean()) for b in np.unique(q))
    b = band(p)
    return {
        "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "ks": float(np.max(tpr - fpr)),
        "brier": brier_score_loss(y, p), "ece": float(ece), "mean_pd": float(p.mean()), "actual": float(y.mean()),
        "bands": {BANDS[i]: {"share": float((b == i).mean()),
                             "actual": float(y[b == i].mean()) if (b == i).any() else float("nan")} for i in range(4)},
    }


def fmt_row(name, m):
    bands = " ".join(f"{m['bands'][k]['share']:6.1%}" for k in BANDS)
    return (f"{name:<26} {m['auc']:.4f} {m['pr_auc']:.4f} {m['ks']:.4f} {m['brier']:.4f} {m['ece']:.4f} "
            f"{m['mean_pd']:6.2%} | {bands}")


# ------------------------------------------------------------------ tuning on validation only
GRID = [dict(max_depth=d, min_child_weight=w) for d in (3, 5, 7) for w in (1, 50)]


def tune(name, cols, X_fit, y_fit, X_val, y_val):
    best = None
    rows = []
    for g in GRID:
        t = time.time()
        m = xgb.XGBClassifier(n_estimators=4000, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="logloss", early_stopping_rounds=100, random_state=RS, n_jobs=-1, **g)
        m.fit(X_fit[cols], y_fit, eval_set=[(X_val[cols], y_val)], verbose=False)
        pv = m.predict_proba(X_val[cols])[:, 1]
        r = dict(**g, trees=m.best_iteration + 1, val_logloss=log_loss(y_val, pv), val_auc=roc_auc_score(y_val, pv),
                 secs=time.time() - t)
        rows.append(r)
        log(f"  {name} {g} -> trees={r['trees']} val_logloss={r['val_logloss']:.5f} val_auc={r['val_auc']:.4f} ({r['secs']:.0f}s)")
        if best is None or r["val_logloss"] < best[0]["val_logloss"]:
            best = (r, m)
    log(f"  {name} chosen on validation: {best[0]}")
    return best[1], best[0], rows


# ------------------------------------------------------------------ fairness audit
def fairness(name, p, y, gender, age_group):
    out = []
    b = band(p)
    for attr, groups in (("gender", gender), ("age", age_group)):
        for g in sorted(groups.dropna().unique(), key=str):
            mask = (groups == g).values
            yy, pp, bb = y[mask], p[mask], b[mask]
            approved = bb == 0
            out.append(dict(model=name, attr=attr, group=g, n=int(mask.sum()),
                            approval_rate=float(approved.mean()),
                            declined_rate=float((bb == 3).mean()),
                            actual_default=float(yy.mean()), mean_pd=float(pp.mean()),
                            calib_ratio=float(pp.mean() / yy.mean()),
                            default_if_approved=float(yy[approved].mean()) if approved.any() else float("nan")))
    return out


# ------------------------------------------------------------------ proxy screen
def proxy_screen(X_fit, X_val, attr_fit, attr_val, kind):
    """How well does each feature alone predict a protected attribute? Group-mean encoding fit on
    the fit split (numeric features in 20 quantile bins, NaN as its own group), scored on validation."""
    res = {}
    for c in X_fit.columns:
        def groups(s, edges=None):  # binning decided on the fit split, applied identically to validation
            if edges is not None:
                return pd.cut(s, edges, include_lowest=True).astype(str)
            return s.astype(str)
        edges = None
        if X_fit[c].nunique() > 25:
            edges = np.unique(np.nanquantile(X_fit[c], np.linspace(0, 1, 21)))
            edges[0], edges[-1] = -np.inf, np.inf
        gf, gv = groups(X_fit[c], edges), groups(X_val[c], edges)
        means = attr_fit.groupby(gf.values).mean()
        enc = gv.map(means).fillna(attr_fit.mean()).values
        if kind == "binary":
            a = roc_auc_score(attr_val, enc); res[c] = max(a, 1 - a)
        else:
            res[c] = 1 - ((attr_val - enc) ** 2).sum() / ((attr_val - attr_val.mean()) ** 2).sum()
    return pd.Series(res).sort_values(ascending=False)


def main():
    t0 = time.time()
    raw = pd.read_csv("data/raw/application_train.csv")
    proc = pd.read_csv("data/processed/application_processed.csv")
    assert (raw["SK_ID_CURR"].values == proc["SK_ID_CURR"].values).all(), "raw/processed row order differs"
    y = raw["TARGET"].values
    X_raw, cats = engineer(raw)
    X_A = proc.drop(columns=["TARGET", "SK_ID_CURR"])
    X_A.columns = [str(c).replace("[", "").replace("]", "").replace("<", "") for c in X_A.columns]
    assert set(X_raw.columns) == set(X_A.columns), set(X_raw.columns) ^ set(X_A.columns)
    X_raw = X_raw[X_A.columns]

    # Identical split to scripts/build_artifacts.py (depends only on n and y)
    idx = np.arange(len(y))
    i_train, i_test = train_test_split(idx, test_size=0.2, random_state=RS, stratify=y)
    i_fit, i_val = train_test_split(i_train, test_size=0.1, random_state=RS, stratify=y[i_train])
    log(f"split: fit={len(i_fit):,} val={len(i_val):,} test={len(i_test):,}")

    B_cols = [c for c in X_A.columns if c not in PROTECTED + DERIVED_FROM_PROTECTED]
    C_cols = UI_FIELDS_C
    Xf, Xv, Xt = X_raw.iloc[i_fit], X_raw.iloc[i_val], X_raw.iloc[i_test]
    yf, yv, yt = y[i_fit], y[i_val], y[i_test]

    # ---- A: the deployed model, on its own (median-imputed) inputs
    pA = core.model.predict_proba(X_A.iloc[i_test][core.FEATURE_COLS])[:, 1]
    log(f"A reproduces deployed test AUC: {roc_auc_score(yt, pA):.4f} (metrics.json: {core.METRICS['auc_roc']})")

    # ---- tune B and C on validation only
    log("tuning B (all features minus protected)")
    mB, bestB, gridB = tune("B", B_cols, Xf, yf, Xv, yv)
    log("tuning C (UI inputs + ratios, minus protected)")
    mC, bestC, gridC = tune("C", C_cols, Xf, yf, Xv, yv)
    pB = mB.predict_proba(Xt[B_cols])[:, 1]
    pC = mC.predict_proba(Xt[C_cols])[:, 1]

    # ---- UI-inputs-only versions of A and B
    # A: the app's current path (Scorer fields + training medians for the rest, ratios recomputed)
    rows = []
    for _, r in X_A.iloc[i_test][UI_FIELDS_A].iterrows():
        raw_in = r.to_dict(); raw_in["HAS_CAR"] = raw_in["FLAG_OWN_CAR"]
        rows.append(core.prepare_features(raw_in)[0])
    pA_ui = core.model.predict_proba(pd.concat(rows, ignore_index=True))[:, 1]
    # B: Scorer fields (minus protected) as entered, everything else missing (NaN)
    XB_ui = pd.DataFrame(np.nan, index=Xt.index, columns=B_cols)
    for c in set(C_cols) & set(B_cols):
        XB_ui[c] = Xt[c]
    XB_ui["DAYS_EMPLOYED"] = -Xt["EMPLOYMENT_YEARS"] * 365  # derived from the UI's employment years
    XB_ui["HAS_CAR"] = Xt["FLAG_OWN_CAR"]
    pB_ui = mB.predict_proba(XB_ui)[:, 1]

    # ---- logistic-regression baseline (B features), imputation fit on the fit split only
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(Xf[B_cols], yf)
    pLR = lr.predict_proba(Xt[B_cols])[:, 1]

    results = {"A  current (full inputs)": metrics(yt, pA), "A  current (UI inputs)": metrics(yt, pA_ui),
               "B  no protected (full)": metrics(yt, pB), "B  no protected (UI inputs)": metrics(yt, pB_ui),
               "C  UI-only model": metrics(yt, pC), "LR baseline (B features)": metrics(yt, pLR)}
    log("\n=== TEST SET (n=%d, used once) ===" % len(yt))
    log(f"{'model':<26} {'AUC':>6} {'PR-AUC':>6} {'KS':>6} {'Brier':>6} {'ECE':>6} {'meanPD':>6} | "
        + " ".join(f"{k[:6]:>6}" for k in BANDS))
    for k, m in results.items():
        log(fmt_row(k, m))
    log(f"actual default rate: {yt.mean():.2%}")
    log("actual default rate per band:")
    for k, m in results.items():
        log(f"  {k:<26} " + "  ".join(f"{b[:6]} {m['bands'][b]['actual']:.1%}" for b in BANDS))
    band_of = {"A": band(pA), "A_ui": band(pA_ui), "B": band(pB), "B_ui": band(pB_ui), "C": band(pC)}
    log(f"decision changes full->UI: A {np.mean(band_of['A'] != band_of['A_ui']):.1%}, "
        f"B {np.mean(band_of['B'] != band_of['B_ui']):.1%}; B vs A (full): {np.mean(band_of['B'] != band_of['A']):.1%}; "
        f"C vs A (full): {np.mean(band_of['C'] != band_of['A']):.1%}")

    # ---- fairness audit (protected attributes from the raw data, audit only)
    rt = raw.iloc[i_test]
    gender = rt["CODE_GENDER"].where(rt["CODE_GENDER"].isin(["F", "M"])).reset_index(drop=True)
    age = (-rt["DAYS_BIRTH"] / 365)
    age_group = pd.cut(age, [0, 25, 35, 45, 55, 65, 200], right=False,
                       labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"]).astype(str).reset_index(drop=True)
    fair = []
    for name, p in (("A", pA), ("B", pB), ("C", pC), ("A_ui", pA_ui), ("B_ui", pB_ui)):
        fair += fairness(name, p, yt, gender, age_group)
    fair = pd.DataFrame(fair)
    log(f"\n=== FAIRNESS AUDIT (test set; 'approval' = AUTO-APPROVE, PD < 10%; XNA gender excluded: "
        f"{int(rt['CODE_GENDER'].eq('XNA').sum())} rows) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        for attr in ("gender", "age"):
            t = fair[fair.attr == attr].pivot_table(index="group", columns="model",
                                                    values=["approval_rate", "calib_ratio"], sort=False)
            log(f"\n-- {attr}: approval rate and calibration (mean PD / actual default)")
            log(t.to_string())
            base = fair[(fair.attr == attr) & (fair.model == "A")][["group", "n", "actual_default"]]
            log(base.to_string(index=False))
        log("\n-- approval-rate ratio (lowest group / highest group), and default rate among approved:")
        for attr in ("gender", "age"):
            for mname in ("A", "B", "C", "A_ui", "B_ui"):
                f = fair[(fair.attr == attr) & (fair.model == mname)]
                log(f"  {attr:<6} {mname:<5} ratio={f.approval_rate.min() / f.approval_rate.max():.3f}  "
                    + "  ".join(f"{g}:{v:.1%}" for g, v in zip(f.group, f.default_if_approved)))

    # ---- proxy screen on B's inputs (fit split -> validation), for the protected attributes
    rf, rv = raw.iloc[i_fit], raw.iloc[i_val]
    gmask_f, gmask_v = rf["CODE_GENDER"].isin(["F", "M"]).values, rv["CODE_GENDER"].isin(["F", "M"]).values
    g_auc = proxy_screen(Xf[B_cols][gmask_f], Xv[B_cols][gmask_v],
                         pd.Series((rf["CODE_GENDER"][gmask_f] == "M").astype(int).values),
                         (rv["CODE_GENDER"][gmask_v] == "M").astype(int).values, "binary")
    a_r2 = proxy_screen(Xf[B_cols], Xv[B_cols], pd.Series((-rf["DAYS_BIRTH"] / 365).values),
                        (-rv["DAYS_BIRTH"] / 365).values, "continuous")
    fam = rf["NAME_FAMILY_STATUS"].eq("Married").astype(int)
    f_auc = proxy_screen(Xf[B_cols], Xv[B_cols], pd.Series(fam.values),
                         rv["NAME_FAMILY_STATUS"].eq("Married").astype(int).values, "binary")
    gain = mB.get_booster().get_score(importance_type="gain")
    grank = {f: i + 1 for i, f in enumerate(sorted(gain, key=gain.get, reverse=True))}
    log("\n=== PROXY SCREEN (single feature -> protected attribute, validation split) ===")
    log("gender (AUC, 0.5 = no signal):  " + ", ".join(f"{k} {v:.3f} [B rank {grank.get(k, '-')}]" for k, v in g_auc.head(8).items()))
    log("age (R^2):                      " + ", ".join(f"{k} {v:.3f} [B rank {grank.get(k, '-')}]" for k, v in a_r2.head(8).items()))
    log("married (AUC):                  " + ", ".join(f"{k} {v:.3f} [B rank {grank.get(k, '-')}]" for k, v in f_auc.head(6).items()))

    # ---- save candidates (deployed artifacts untouched)
    mB.save_model(OUT / "B_no_protected.json")
    mC.save_model(OUT / "C_ui_only.json")
    report = {"split": {"fit": len(i_fit), "val": len(i_val), "test": len(i_test)},
              "features": {"B": B_cols, "C": C_cols, "removed": PROTECTED + DERIVED_FROM_PROTECTED},
              "chosen": {"B": bestB, "C": bestC}, "grid": {"B": gridB, "C": gridC},
              "test": results, "fairness": fair.to_dict(orient="records"),
              "proxies": {"gender_auc": g_auc.head(15).to_dict(), "age_r2": a_r2.head(15).to_dict(),
                          "married_auc": f_auc.head(15).to_dict()},
              "categories": cats}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"\nsaved candidates + report to {OUT.relative_to(ROOT)} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()

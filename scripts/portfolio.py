"""Portfolio optimization with amortised loans, using the deployed model's (C) default probabilities.

    python scripts/portfolio.py

Publishes the 5% per-loan cap (10% and 2% as comparison), a robustness range over repeated
candidate samples, and a backtest of the selected loans against their actual outcomes.

Applicant-level data never leaves this machine: the script writes only aggregates to
models/portfolio_summary.json (committed; read by the app and /portfolio).

Assumptions (amounts are in the dataset's currency units, which are unspecified; not dollars):
  * Loan rate 12% a year nominal, charged monthly (1% a month) = 12.68% effective annual rate.
  * AMT_ANNUITY is the monthly instalment. The term n (months) is the one that amortises
    AMT_CREDIT at that rate: n = -ln(1 - r*P/A) / ln(1 + r). If the instalment doesn't exceed
    the first month's interest (A <= r*P) the loan never repays at that rate: it is flagged and
    excluded. Terms over 360 months (policy maximum) are excluded.
  * The model's PD is read as the probability that the loan defaults over its life.
  * Conservative default timing: a defaulting loan pays no instalments and returns
    (1 - LGD) x principal 12 months after origination. LGD = 60%.
  * CPLEX objective: maximise total expected profit = sum of (1 - PD)(n*A - P) - PD * LGD * P.
  * Expected annualised return = monthly IRR of the selected portfolio's expected cash flows,
    compounded over 12 months: an EFFECTIVE annual rate, comparable with the loan's 12.68%
    effective rate. It is before funding and operating costs.
  * Candidates: 500 applicants drawn at random from the test set (never seen in training).
    Budget 10,000,000; at least 20 loans; PD above 35% excluded (policy decline).
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from docplex.mp.model import Model
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import C_FEATURES, RANDOM_STATE, engineer, split  # noqa: E402

ANNUAL_RATE, LGD, RECOVERY_MONTH = 0.12, 0.60, 12
MONTHLY_RATE = ANNUAL_RATE / 12
EFFECTIVE_LOAN_RATE = (1 + MONTHLY_RATE) ** 12 - 1
BUDGET, MIN_LOANS, MAX_PD, MAX_TERM, N_CANDIDATES = 10_000_000, 20, 0.35, 360, 500
PUBLISHED_CAP, COMPARISON_CAPS = 0.05, [0.10, 0.02]
ROBUSTNESS_SAMPLES, ROBUSTNESS_TIME_LIMIT_S = 50, 600
BANDS = ["AUTO-APPROVE", "MANUAL REVIEW", "SENIOR REVIEW", "DECLINED"]
OUT = ROOT / "models" / "portfolio_summary.json"


def test_pool() -> pd.DataFrame:
    """Every test-set applicant with the loan economics and model C's PD (stays in memory)."""
    raw = pd.read_csv(ROOT / "data/raw/application_train.csv")
    X, _ = engineer(raw)
    y = raw["TARGET"].values
    _, i_test, _, _ = split(y)
    m = xgb.XGBClassifier()
    m.load_model(ROOT / "models/xgboost_champion.json")
    test = X.iloc[i_test]
    df = pd.DataFrame({"principal": test["AMT_CREDIT"].values, "instalment": test["AMT_ANNUITY"].values,
                       "pd": m.predict_proba(test[C_FEATURES])[:, 1], "defaulted": y[i_test]})
    df = df.dropna(subset=["principal", "instalment"]).reset_index(drop=True)
    covers = df["instalment"] > MONTHLY_RATE * df["principal"]
    df["never_repays"] = ~covers
    df["term"] = np.where(covers, -np.log(1 - MONTHLY_RATE * df["principal"] / df["instalment"].where(covers))
                          / math.log(1 + MONTHLY_RATE), np.nan)
    df["expected_profit"] = ((1 - df["pd"]) * (df["term"] * df["instalment"] - df["principal"])
                             - df["pd"] * LGD * df["principal"])
    df["band"] = np.select([df["pd"] < .10, df["pd"] < .25, df["pd"] < .35], BANDS[:3], BANDS[3])
    return df


def irr_monthly(sel: pd.DataFrame) -> float:
    """Monthly IRR of the selection's expected cash flows (fractional final instalment)."""
    horizon = int(math.ceil(max(sel["term"].max(), RECOVERY_MONTH)))
    cf = np.zeros(horizon + 1)
    cf[0] = -sel["principal"].sum()
    for term, inst, pd_, principal in sel[["term", "instalment", "pd", "principal"]].itertuples(index=False):
        full = int(term)
        cf[1:full + 1] += (1 - pd_) * inst
        if term > full:
            cf[full + 1] += (1 - pd_) * inst * (term - full)
        cf[RECOVERY_MONTH] += pd_ * (1 - LGD) * principal
    t = np.arange(len(cf))
    return brentq(lambda m: float(np.sum(cf / (1 + m) ** t)), -0.99, 1.0)


def solve(cand: pd.DataFrame, cap, use_pd_limit=True, use_min=True):
    mdl = Model(name="portfolio")
    x = mdl.binary_var_list(len(cand), name="x")
    excluded = {"never repays at 12%": 0, f"term over {MAX_TERM} months": 0, "PD over 35%": 0, "over per-loan cap": 0}
    for i, (nr, term, pd_, principal) in enumerate(cand[["never_repays", "term", "pd", "principal"]].itertuples(index=False)):
        reason = ("never repays at 12%" if nr else f"term over {MAX_TERM} months" if term > MAX_TERM else
                  "PD over 35%" if use_pd_limit and pd_ > MAX_PD else
                  "over per-loan cap" if cap is not None and principal > cap * BUDGET else None)
        if reason:
            x[i].ub = 0  # a bound, not a constraint
            excluded[reason] += 1
    ok = [i for i in range(len(cand)) if not cand["never_repays"].iat[i]]
    mdl.add_constraint(mdl.sum(x[i] * cand["principal"].iat[i] for i in ok) <= BUDGET, "budget")
    if use_min:
        mdl.add_constraint(mdl.sum(x) >= MIN_LOANS, "min_loans")
    mdl.maximize(mdl.sum(x[i] * cand["expected_profit"].iat[i] for i in ok))
    if not mdl.solve(log_output=False):
        return None, excluded
    return cand.iloc[[i for i in range(len(cand)) if x[i].solution_value > 0.5]], excluded


def describe(sel, cand, excluded, cap) -> dict:
    """Aggregates only: no per-loan values."""
    used = float(sel["principal"].sum())
    m = irr_monthly(sel)
    left_out = cand[~cand.index.isin(sel.index) & ~cand["never_repays"] & (cand["term"] <= MAX_TERM)
                    & (cand["pd"] <= MAX_PD) & (cand["principal"] <= cap * BUDGET) & (cand["expected_profit"] > 0)]
    return {
        "per_loan_cap_share": cap, "per_loan_cap": cap * BUDGET,
        "loans_selected": int(len(sel)), "capital_deployed": round(used, 0),
        "budget_used_share": round(used / BUDGET, 4),
        "expected_profit": round(float(sel["expected_profit"].sum()), 0),
        "expected_profit_per_unit_capital_over_loan_life": round(float(sel["expected_profit"].sum()) / used, 4),
        "expected_annualised_return_effective": round((1 + m) ** 12 - 1, 4),
        "expected_annualised_return_nominal": round(12 * m, 4),
        "avg_predicted_pd": round(float(sel["pd"].mean()), 4),
        "capital_weighted_predicted_pd": round(float((sel["pd"] * sel["principal"]).sum()) / used, 4),
        "avg_term_months": round(float(sel["term"].mean()), 1),
        "selected_by_band": {b: int((sel["band"] == b).sum()) for b in BANDS},
        "candidates_excluded": excluded,
        "budget_binding": bool(left_out.empty is False and BUDGET - used < left_out["principal"].min()),
        "all_profitable_eligible_candidates_selected": bool(left_out.empty),
    }


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    t0 = time.time()
    pool = test_pool()
    sha = hashlib.sha256((ROOT / "models/xgboost_champion.json").read_bytes()).hexdigest()
    print(f"test pool: {len(pool):,} applicants | never repay at 12%: {int(pool['never_repays'].sum())} | "
          f"mean PD {pool['pd'].mean():.2%}")

    # ---- published sample (seed 42), all caps
    cand = pool.sample(N_CANDIDATES, random_state=RANDOM_STATE)
    caps = {}
    nocap, _ = solve(cand, None)
    for cap in [PUBLISHED_CAP] + COMPARISON_CAPS:
        sel, exc = solve(cand, cap)
        caps[f"{cap:.0%}"] = describe(sel, cand, exc, cap)
        caps[f"{cap:.0%}"]["cap_binding"] = bool(sel["expected_profit"].sum() < nocap["expected_profit"].sum() - 1e-6)
        relax_min, _ = solve(cand, cap, use_min=False)
        relax_pd, _ = solve(cand, cap, use_pd_limit=False)
        caps[f"{cap:.0%}"]["min_loans_binding"] = bool(relax_min["expected_profit"].sum() > sel["expected_profit"].sum() + 1e-6)
        caps[f"{cap:.0%}"]["pd_limit_binding"] = bool(relax_pd["expected_profit"].sum() > sel["expected_profit"].sum() + 1e-6)

    # ---- robustness: the 5% portfolio on repeated random candidate samples
    runs, chosen = [], []
    for s in range(ROBUSTNESS_SAMPLES):
        if time.time() - t0 > ROBUSTNESS_TIME_LIMIT_S:
            break
        c = pool.sample(N_CANDIDATES, random_state=1000 + s)
        sel, _ = solve(c, PUBLISHED_CAP)
        runs.append({"ret": (1 + irr_monthly(sel)) ** 12 - 1, "loans": len(sel), "capital": sel["principal"].sum()})
        chosen.append(sel)
    r = pd.DataFrame(runs)
    q = lambda col: {"median": round(float(r[col].median()), 4), "p5": round(float(r[col].quantile(.05)), 4),  # noqa: E731
                     "p95": round(float(r[col].quantile(.95)), 4)}
    allsel = pd.concat(chosen)
    # Samples overlap, so count each distinct loan once: the interval assumes independent loans
    distinct = allsel[~allsel.index.duplicated()]
    k, n = int(distinct["defaulted"].sum()), len(distinct)
    lo, hi = wilson(k, n)
    pred = float(distinct["pd"].mean())
    backtest = {
        "distinct_loans": n, "loan_selections_across_samples": len(allsel), "defaults": k,
        "avg_predicted_pd": round(pred, 4), "actual_default_rate": round(k / n, 4),
        "actual_default_rate_95ci": [round(lo, 4), round(hi, 4)],
        "actual_clearly_higher_than_predicted": bool(lo > pred),
        "distinct_loans_by_band": {b: int((distinct["band"] == b).sum()) for b in BANDS},
        "note": "Computed on distinct loans: a loan selected in several samples counts once. The 95% "
                "interval is a Wilson interval for the actual default rate.",
    }

    summary = {
        "description": "Aggregate-only summary of the CPLEX loan-portfolio optimization. No applicant "
                       "IDs or per-loan rows.",
        "currency": "dataset units (unspecified; not dollars)",
        "model_sha256": sha,
        "assumptions": {
            "loan_rate_nominal_annual": ANNUAL_RATE, "loan_rate_effective_annual": round(EFFECTIVE_LOAN_RATE, 4),
            "loss_given_default": LGD, "recovery_month": RECOVERY_MONTH, "budget": BUDGET,
            "min_loans": MIN_LOANS, "max_pd": MAX_PD, "max_term_months": MAX_TERM, "candidates": N_CANDIDATES,
            "term": "the term that amortises the loan at 12% given its instalment",
            "default_timing": "no instalments paid; (1 - LGD) of principal recovered at month 12",
            "objective": "maximise total expected profit",
            "return": "expected annualised return = monthly IRR of expected cash flows compounded over "
                      "12 months (effective rate), before funding and operating costs",
        },
        "published_cap": f"{PUBLISHED_CAP:.0%}",
        "caps": caps,
        "robustness": {"cap": f"{PUBLISHED_CAP:.0%}", "samples": len(r), "seeds": f"1000-{999 + len(r)}",
                       "expected_annualised_return_effective": q("ret"), "loans_selected": q("loans"),
                       "capital_deployed": q("capital")},
        "backtest": backtest,
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"caps": caps, "robustness": summary["robustness"], "backtest": backtest}, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

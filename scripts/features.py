"""Feature engineering from the raw Home Credit CSV, shared by build_artifacts.py and
retrain_experiment.py so the deployed model and the experiment use identical features."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# Never model inputs (used only for the offline fairness audit)
PROTECTED = ["CODE_GENDER", "DAYS_BIRTH", "AGE_YEARS", "NAME_FAMILY_STATUS", "CNT_FAM_MEMBERS", "CNT_CHILDREN"]
DERIVED_FROM_PROTECTED = ["INCOME_PER_PERSON"]  # income / CNT_FAM_MEMBERS

# Model C: what the Scorer collects (minus protected fields), plus ratios computed from it
RATIOS = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_GOODS_RATIO", "LOAN_TERM_MONTHS"]
C_INPUTS = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "AMT_GOODS_PRICE", "EMPLOYMENT_YEARS", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
]
C_FEATURES = C_INPUTS + RATIOS
REQUIRED_MAX_MISSING = 0.005  # an input is required if missing in < 0.5% of training rows


def engineer(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Notebook 02's feature engineering, but missing values stay NaN (no imputation) and
    categoricals are coded 0..k-1 over observed labels, with missing as NaN."""
    df = raw.drop(columns=[c for c in raw.columns if c.endswith(("_AVG", "_MODE", "_MEDI"))])
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"] / 365).astype(int)
    df["DAYS_EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)  # pensioner / unemployed
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["EMPLOYMENT_YEARS"] = -df["DAYS_EMPLOYED"] / 365
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["LOAN_TERM_MONTHS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, 1)
    df["HAS_CAR"] = df["OWN_CAR_AGE"].notna().astype(int)
    df = df.drop(columns=["OWN_CAR_AGE"])
    df["DOCUMENT_COUNT"] = df[[c for c in df.columns if c.startswith("FLAG_DOCUMENT")]].sum(axis=1)
    cats = {}
    for col in df.select_dtypes(include="object").columns:
        labels = sorted(df[col].dropna().unique())
        cats[col] = {lbl: i for i, lbl in enumerate(labels)}
        df[col] = df[col].map(cats[col]).astype(float)
    return df.drop(columns=["SK_ID_CURR", "TARGET"]), cats


def split(y: np.ndarray):
    """The project's fixed split: 80/20 train/test, then 90/10 fit/validation inside train.
    Depends only on the number of rows and y, so it matches every earlier run."""
    idx = np.arange(len(y))
    i_train, i_test = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    i_fit, i_val = train_test_split(i_train, test_size=0.1, random_state=RANDOM_STATE, stratify=y[i_train])
    return i_train, i_test, i_fit, i_val

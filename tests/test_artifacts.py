"""The model, categories.json, metrics.json and feature_defaults.json must describe the same model.
These fail if one artifact is replaced without the others (rebuild with scripts/build_artifacts.py)."""
import hashlib
import json

import pytest

from tests.conftest import ROOT

M = ROOT / "models"


@pytest.fixture(scope="module")
def art():
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(M / "xgboost_champion.json")
    return {
        "features": list(model.get_booster().feature_names),
        "metrics": json.loads((M / "metrics.json").read_text()),
        "categories": json.loads((M / "categories.json").read_text()),
        "defaults": json.loads((M / "feature_defaults.json").read_text()),
    }


def test_model_hash_matches_metrics(art):
    sha = hashlib.sha256((M / "xgboost_champion.json").read_bytes()).hexdigest()
    assert art["metrics"]["model_sha256"] == sha, "metrics.json describes a different model file"


def test_feature_lists_agree(art):
    assert art["metrics"]["features"] == art["features"]
    assert set(art["defaults"]) == set(art["features"])
    assert art["metrics"]["n_features"] == len(art["features"])


def test_categories_cover_categorical_inputs(art):
    cats = art["categories"]
    assert set(cats) <= set(art["features"])
    for f in art["metrics"]["inputs"]:
        if f.startswith(("NAME_", "OCCUPATION_", "FLAG_OWN_")):
            assert f in cats, f"{f} has no category map"
    for f, mapping in cats.items():
        assert sorted(mapping.values()) == list(range(len(mapping))), f"{f} codes are not 0..k-1"
        assert "MISSING" not in mapping, f"{f}: missing must be NaN, not a category"


def test_input_rules_follow_training_missing_rates(art):
    m = art["metrics"]
    assert set(m["required_inputs"]) | set(m["optional_inputs"]) == set(m["inputs"])
    assert not set(m["required_inputs"]) & set(m["optional_inputs"])
    for f in m["required_inputs"]:
        assert m["training_missing_rate"][f] < 0.005
    for f in m["optional_inputs"]:
        assert m["training_missing_rate"][f] >= 0.005


def test_no_protected_features(art):
    removed = set(art["metrics"]["removed_features"])
    assert {"CODE_GENDER", "AGE_YEARS", "DAYS_BIRTH", "NAME_FAMILY_STATUS",
            "CNT_FAM_MEMBERS", "CNT_CHILDREN", "INCOME_PER_PERSON"} <= removed
    assert not removed & set(art["features"])


def test_native_missing_and_metrics_present(art):
    m = art["metrics"]
    assert m["native_missing"] is True
    for k in ("auc_roc", "pr_auc", "ks", "brier", "ece", "mean_predicted_pd", "actual_default_rate"):
        assert 0 < m[k] < 1
    assert abs(sum(b["share"] for b in m["decision_bands"].values()) - 1) < 1e-3

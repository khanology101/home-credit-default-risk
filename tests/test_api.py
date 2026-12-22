"""REST API: input rules, missing values, removed features, portfolio and agent fallback."""
import math

import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_complete_applicant(client, applicant):
    r = client.post("/score", json={"features": applicant})
    assert r.status_code == 200
    b = r.json()
    assert b["decision"] in {"AUTO-APPROVE", "MANUAL REVIEW", "SENIOR REVIEW", "DECLINED"}
    assert 0 < b["default_probability"] < 1
    d = b["derived"]
    assert d["CREDIT_INCOME_RATIO"] == pytest.approx(500000 / 180000, rel=1e-3)
    assert d["LOAN_TERM_MONTHS"] == pytest.approx(20.0)
    assert "INCOME_PER_PERSON" not in d  # derived from family size: removed


@pytest.mark.parametrize("field", ["AMT_INCOME_TOTAL", "EXT_SOURCE_2", "NAME_HOUSING_TYPE", "AMT_ANNUITY"])
def test_missing_required_input_is_422(client, applicant, field):
    del applicant[field]
    r = client.post("/score", json={"features": applicant})
    assert r.status_code == 422
    assert "Missing required input" in r.json()["detail"] and field in r.json()["detail"]


@pytest.mark.parametrize("blank", [None, ""])
def test_blank_required_input_is_422(client, applicant, blank):
    applicant["AMT_CREDIT"] = blank
    assert client.post("/score", json={"features": applicant}).status_code == 422


def test_optional_inputs_may_be_blank(client, applicant):
    for blank in ({}, {"EXT_SOURCE_1": None, "EXT_SOURCE_3": "", "OCCUPATION_TYPE": None, "EMPLOYMENT_YEARS": None}):
        r = client.post("/score", json={"features": {**applicant, **blank}})
        assert r.status_code == 200


def test_blank_optional_inputs_are_missing_not_medians(core, applicant):
    row, _ = core.prepare_features(applicant)
    for f in core.OPTIONAL_INPUTS:
        assert math.isnan(row[f].iloc[0]), f"{f} should be passed as missing"


def test_explain_returns_valid_json_with_missing_values(client, applicant):
    r = client.post("/explain", json={"features": applicant})
    assert r.status_code == 200
    factors = r.json()["top_factors"]
    assert len(factors) == 10
    assert all(f["feature_value"] is None or math.isfinite(f["feature_value"]) for f in factors)


def test_removed_features_are_ignored(client, applicant):
    base = client.post("/score", json={"features": applicant}).json()
    r = client.post("/score", json={"features": {**applicant, "CODE_GENDER": 1, "AGE_YEARS": 5,
                                                 "NAME_FAMILY_STATUS": 1, "SK_ID_CURR": 100002}})
    assert r.status_code == 200
    assert r.json()["default_probability"] == base["default_probability"]
    note = " ".join(r.json()["warnings"])
    assert "CODE_GENDER" in note and "AGE_YEARS" in note and "SK_ID_CURR" in note


@pytest.mark.parametrize("field,value", [
    ("EXT_SOURCE_2", "abc"), ("EXT_SOURCE_2", "nan"), ("AMT_INCOME_TOTAL", "inf"),
    ("EXT_SOURCE_2", 5), ("AMT_INCOME_TOTAL", 0), ("NAME_EDUCATION_TYPE", 99), ("FLAG_OWN_CAR", 0.5),
])
def test_invalid_values_are_422(client, applicant, field, value):
    applicant[field] = value
    assert client.post("/score", json={"features": applicant}).status_code == 422


def test_malformed_requests_are_422(client):
    assert client.post("/score", json={"features": [1, 2]}).status_code == 422
    assert client.post("/score", content=b"{bad", headers={"Content-Type": "application/json"}).status_code == 422


def test_stale_ratio_is_recomputed(client, applicant):
    r = client.post("/score", json={"features": {**applicant, "CREDIT_INCOME_RATIO": 9.9}})
    assert r.json()["derived"]["CREDIT_INCOME_RATIO"] == pytest.approx(500000 / 180000, rel=1e-3)
    assert any("CREDIT_INCOME_RATIO recomputed" in w for w in r.json()["warnings"])


def test_portfolio_missing_summary_is_503(client, core, monkeypatch, tmp_path):
    monkeypatch.setattr(core, "PORTFOLIO_SUMMARY", tmp_path / "absent.json")
    r = client.get("/portfolio")
    assert r.status_code == 503 and "not available" in r.json()["detail"]


def test_portfolio_summary_is_aggregate_only(client):
    r = client.get("/portfolio")
    assert r.status_code == 200
    b = r.json()
    assert b["published_cap"] == "5%" and b["matches_deployed_model"] is True
    assert set(b["caps"]) == {"10%", "5%", "2%"}
    text = r.text.lower()
    for banned in ("applicant_id", "sk_id_curr", "risk_adj", "raroc", "$"):
        assert banned not in text
    # every value is a scalar, a short list (a confidence interval) or a nested dict of those
    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            assert len(v) <= 2, "per-loan lists are not allowed"
    walk(b)


def test_portfolio_flags_a_stale_summary(client, core, monkeypatch, tmp_path):
    import json
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"model_sha256": "something-else"}))
    monkeypatch.setattr(core, "PORTFOLIO_SUMMARY", f)
    assert client.get("/portfolio").json()["matches_deployed_model"] is False


def test_ask_without_llm_uses_fallback(client, applicant):
    score = client.post("/score", json={"features": applicant}).json()
    r = client.post("/ask", json={"features": applicant, "question": "What is the risk level?"})
    assert r.status_code == 200
    b = r.json()
    assert b["llm_used"] is False and b["decision"] == score["decision"]
    assert b["answer"].startswith(f"FINAL ANSWER: {score['decision']}")


def test_ask_rejects_empty_question_and_bad_input(client, applicant):
    assert client.post("/ask", json={"features": applicant, "question": "  "}).status_code == 422
    del applicant["AMT_CREDIT"]
    assert client.post("/ask", json={"features": applicant, "question": "x"}).status_code == 422

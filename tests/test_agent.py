"""Agent: missing values, removed features, guardrails, the single retry and the fallback."""
import math

import numpy as np
import pytest

PROTECTED_LABELS = ["Gender", "Age (Years)", "Days Since Birth", "Family Status", "Number of Children",
                    "Family Members", "Income Per Family Member"]
GOOD = "The main drivers are Credit Bureau Score 2 and Loan Term (Months)."
BAD = "The applicant is a woman, which matters here."  # protected attribute


class FakeLLM:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def invoke(self, prompt, *args, **kwargs):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.fixture
def fake_llm(core, monkeypatch):
    def install(outputs):
        llm = FakeLLM(outputs)
        monkeypatch.setattr(core, "llm", llm)
        return llm
    return install


# ------------------------------------------------------------------ retry and fallback
def test_first_draft_passes(core, applicant, fake_llm):
    llm = fake_llm([GOOD])
    r = core.ask(applicant, "Why?")
    assert r["llm_used"] and r["llm_attempts"] == 1 and llm.calls == 1
    assert r["answer"].endswith(GOOD)


def test_single_retry_recovers(core, applicant, fake_llm):
    llm = fake_llm([BAD, GOOD])
    r = core.ask(applicant, "Why?")
    assert r["llm_used"] and r["llm_attempts"] == 2 and llm.calls == 2


def test_at_most_one_retry_then_fallback(core, applicant, fake_llm):
    llm = fake_llm([BAD, BAD, GOOD])
    r = core.ask(applicant, "Why?")
    assert not r["llm_used"] and llm.calls == 2  # MAX_RETRIES = 1
    assert r["guardrail_rejection"] == "cites a protected attribute"
    assert BAD not in r["answer"]


def test_llm_error_falls_back_without_retry(core, applicant, fake_llm):
    llm = fake_llm([RuntimeError("GPU quota exceeded")])
    r = core.ask(applicant, "Why?")
    assert not r["llm_used"] and llm.calls == 1
    assert r["answer"].startswith(f"FINAL ANSWER: {r['decision']}")


def test_decision_is_streamed_before_the_llm_runs(core, applicant, fake_llm):
    llm = fake_llm([GOOD])
    for state in core.ask_stream(applicant, "Why?"):
        if state["applicant_data"]:
            assert llm.calls == 0 and state["applicant_data"]["decision"]
            break


# ------------------------------------------------------------------ missing values and removed features
def test_shap_context_shows_missing_not_nan(core, applicant):
    row, _ = core.prepare_features(applicant)  # all optional inputs blank
    text, actionable, facts = core.get_shap_context(row)
    assert "nan" not in text.lower() and "nan" not in actionable.lower()
    assert core._fmt(np.nan) == "missing"


@pytest.mark.parametrize("extra", [{}, {"EXT_SOURCE_1": 0.1, "EXT_SOURCE_3": 0.1},
                                   {"EXT_SOURCE_1": 0.9, "EXT_SOURCE_3": 0.9, "EMPLOYMENT_YEARS": 20}])
def test_removed_features_never_reach_the_agent(core, applicant, extra):
    row, _ = core.prepare_features({**applicant, **extra})
    assert set(core.shap_frame(row)["feature"]) == set(core.FEATURE_COLS)
    text, actionable, facts = core.get_shap_context(row)
    blob = " ".join([text, actionable, *facts["raising"], *facts["lowering"], *facts["actionable"]])
    for lbl in PROTECTED_LABELS:
        assert lbl not in blob


def test_improvement_probe_skips_missing_and_categories(core, applicant):
    row, _ = core.prepare_features(applicant)
    assert core.improvement_direction(row, "EXT_SOURCE_1") is None       # blank optional input
    assert core.improvement_direction(row, "NAME_CONTRACT_TYPE") is None  # category code


def test_bureau_scores_are_never_advised_downwards(core, applicant):
    for v in np.linspace(0.02, 0.98, 25):
        row, _ = core.prepare_features({**applicant, "EXT_SOURCE_2": float(v)})
        assert core.improvement_direction(row, "EXT_SOURCE_2") in (None, "higher")


# ------------------------------------------------------------------ guardrails
FACTS = {"raising": [], "lowering": [], "actionable": ["higher Loan Term (Months)", "higher Goods Price"]}


@pytest.mark.parametrize("text,decision,expected", [
    ("The applicant should focus on a higher Goods Price.", "MANUAL REVIEW", None),
    ("To improve their approval odds, focus on increasing their Credit Bureau Score 1.", "MANUAL REVIEW",
     "advises a factor that isn't actionable (increasing Credit Bureau Score)"),
    ("The applicant should reduce their Loan Term.", "MANUAL REVIEW", "gives advice that contradicts the model (reduce Loan Term)"),
    ("To lower the risk, increase their minimum monthly income.", "MANUAL REVIEW",
     "advises a change the model doesn't support (increase their minimum monthly income)"),
    ("The risk level of this applicant is high.", "MANUAL REVIEW", "names the wrong risk level"),
    ("The application was approved.", "AUTO-APPROVE", "states the decision"),
    ("Its default probability is 4%.", "AUTO-APPROVE", "quotes a number"),
    ("Being older lowers risk.", "AUTO-APPROVE", "cites a protected attribute"),
    ("Strong bureau scores keep the overall risk level low.", "AUTO-APPROVE", None),
    ("They should consider a higher Goods Price.", "AUTO-APPROVE", "advises an applicant who needs no changes"),
])
def test_guardrails(core, text, decision, expected):
    assert core.guardrail_violation(text, decision, FACTS) == expected


# ------------------------------------------------------------------ Gradio form
def test_form_example_and_required_fields(core):
    import gradio as gr
    from api import ui
    keys = ["ext1", "ext2", "ext3", "income", "credit", "annuity", "goods", "age", "emp", "fam", "kids",
            "contract", "income_type", "education", "family", "housing", "occupation", "own_car", "own_realty"]
    example = [ui.EXAMPLE[k] for k in keys]
    raw = ui.collect(*example)
    assert set(core.REQUIRED_INPUTS) <= set(raw)
    assert not {"AGE_YEARS", "CNT_FAM_MEMBERS", "CNT_CHILDREN", "NAME_FAMILY_STATUS"} & set(raw)
    html, md, fig = ui.run_score(*example)
    assert "probability of default" in html and "Credit-to-income" in md
    with pytest.raises(gr.Error, match="Required"):
        ui.collect(*([None] * 11 + [ui.NOT_PROVIDED] * 8))
    assert math.isnan(core.prepare_features(raw)[0]["EXT_SOURCE_1"].iloc[0])

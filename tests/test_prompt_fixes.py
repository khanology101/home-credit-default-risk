"""Policy text, risk names, lowering factors, lever probing and the number rule (prompt fixes)."""
import hashlib
import re

import numpy as np
import pytest


# ------------------------------------------------------------------ currency and risk names
def test_policy_has_no_currency_symbol(core):
    for d in core.POLICY_DOCS:
        assert "$" not in d.page_content


def test_one_set_of_risk_names(core):
    policy = core.POLICY_DOCS[1].page_content.lower()
    for decision, level, lo, hi, action in core.BANDS:
        assert f"{level} risk: {core.band_range(lo, hi).lower()}" in policy  # policy text
        assert core.RISK_LEVEL[decision] == level                             # facts + guardrails
        assert core.RISK_BAND[decision].startswith(level.upper())             # fact sentence
    assert "medium" not in policy


def test_ui_uses_the_same_decisions(core):
    from api import ui
    assert set(ui.BADGE_COLORS) == {d for d, *_ in core.BANDS}


@pytest.mark.parametrize("pd_,expected", [(0.0, "AUTO-APPROVE"), (0.0999, "AUTO-APPROVE"), (0.10, "MANUAL REVIEW"),
                                          (0.2499, "MANUAL REVIEW"), (0.25, "SENIOR REVIEW"), (0.3499, "SENIOR REVIEW"),
                                          (0.35, "DECLINED"), (1.0, "DECLINED")])
def test_band_boundaries_unchanged(core, pd_, expected):
    assert core.get_decision(pd_) == expected


def test_guardrail_level_words_match_band_names(core):
    for decision, level, *_ in core.BANDS:
        assert core.guardrail_violation(f"This is a {level} risk applicant.", decision,
                                        {"actionable": []}) in (None, "advises an applicant who needs no changes")
        other = next(l for d, l, *_ in core.BANDS if d != decision)
        assert core.guardrail_violation(f"This is a {other} risk applicant.", decision,
                                        {"actionable": []}) == "names the wrong risk level"


# ------------------------------------------------------------------ FAISS rebuilt from the current policy
class HashEmbeddings:
    """Deterministic stand-in for an embedding model (no download)."""
    def _v(self, t):
        h = hashlib.sha256(t.encode()).digest()
        return [b / 255 for b in h[:16]]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)

    def __call__(self, text):
        return self._v(text)


def test_faiss_index_is_built_from_current_policy(core):
    retriever = core.build_retriever(HashEmbeddings())
    stored = " ".join(d.page_content for d in retriever.vectorstore.docstore._dict.values())
    assert "$" not in stored and "Moderate risk" in stored and "Medium" not in stored


# ------------------------------------------------------------------ lowering factors
def test_lowering_none_is_explained(core, applicant):
    weak = {**applicant, "EXT_SOURCE_2": 0.05, "EXT_SOURCE_3": 0.05, "EXT_SOURCE_1": 0.05}
    row, _ = core.prepare_features(weak)
    _, _, facts = core.get_shap_context(row)
    if facts["lowering"]:
        assert facts["lowering_text"] == ", ".join(facts["lowering"])
    else:
        assert re.match(r"none among the main factors; the strongest factor that lowers risk is \w|none: every", facts["lowering_text"])
    assert facts["lowering_text"] != "none"


# ------------------------------------------------------------------ levers recompute the instalment and ratios
def test_longer_term_recomputes_instalment_and_ratios(core, applicant):
    row, _ = core.prepare_features(applicant)
    moved = core.lever_probe(row, "term", "higher")
    credit, income = applicant["AMT_CREDIT"], applicant["AMT_INCOME_TOTAL"]
    term = credit / applicant["AMT_ANNUITY"] * 1.1
    annuity = credit / term
    v = lambda f: float(moved[f].iloc[0])  # noqa: E731
    assert v("AMT_CREDIT") == pytest.approx(credit)
    assert v("AMT_ANNUITY") == pytest.approx(annuity)
    assert v("LOAN_TERM_MONTHS") == pytest.approx(term)
    assert v("ANNUITY_INCOME_RATIO") == pytest.approx(annuity / income)
    assert v("CREDIT_INCOME_RATIO") == pytest.approx(credit / income)


def test_smaller_loan_keeps_term_and_rescales_instalment(core, applicant):
    row, _ = core.prepare_features(applicant)
    moved = core.lever_probe(row, "loan_amount", "lower")
    term = applicant["AMT_CREDIT"] / applicant["AMT_ANNUITY"]
    v = lambda f: float(moved[f].iloc[0])  # noqa: E731
    assert v("AMT_CREDIT") == pytest.approx(applicant["AMT_CREDIT"] * 0.9)
    assert v("LOAN_TERM_MONTHS") == pytest.approx(term)
    assert v("CREDIT_GOODS_RATIO") == pytest.approx(applicant["AMT_CREDIT"] * 0.9 / applicant["AMT_GOODS_PRICE"])


def test_income_and_bureau_scores_are_only_advised_upwards(core, applicant):
    for v in np.linspace(0.05, 0.95, 10):
        row, _ = core.prepare_features({**applicant, "EXT_SOURCE_2": float(v), "AMT_INCOME_TOTAL": 40000 + v * 400000})
        for lever in ("EXT_SOURCE_2", "income"):
            assert core.lever_direction(row, lever) in (None, "higher")


def test_actionable_facts_name_levers_in_plain_words(core, applicant):
    weak = {**applicant, "EXT_SOURCE_2": 0.2, "AMT_ANNUITY": 50000}
    row, _ = core.prepare_features(weak)
    _, _, facts = core.get_shap_context(row)
    for item in facts["actionable"]:
        word, lever = item.split(" ", 1)
        assert word in core.WORD_TO_DIRECTION and lever in core.LEVER_LABEL.values()


# ------------------------------------------------------------------ the number rule
FACTS = {"actionable": ["higher Credit Bureau Score 2", "higher Credit Bureau Score 3", "longer Loan Term (Months)"]}


@pytest.mark.parametrize("text", [
    "The applicant should focus on improving Credit Bureau Scores 2 and 3, as well as extending the Loan Term.",
    "Focus on Credit Bureau Score 2 and Credit Bureau Score 3.",
    "Credit Bureau Scores 2, 3 and 1 matter most here.",
    "A higher Credit Bureau Score 2 would help.",
])
def test_number_rule_accepts_factor_names(core, text):
    assert core.guardrail_violation(text, "MANUAL REVIEW", FACTS) != "quotes a number"


@pytest.mark.parametrize("text", [
    "Credit Bureau Score 2 is 0.35, which is low.",
    "The applicant's credit score of 3 is a concern.",
    "Their income of 150,000 is modest.",
    "A 20-month term would help.",
    "Credit Bureau Score 7 is weak.",
    "The default probability is 18%.",
])
def test_number_rule_still_catches_figures(core, text):
    assert core.guardrail_violation(text, "MANUAL REVIEW", FACTS) == "quotes a number"


def test_measured_7b_answer_now_passes(core):
    # Answer returned by Qwen2.5-7B-Instruct on the ZeroGPU latency test (six identical runs)
    a = "The applicant should focus on improving Credit Bureau Scores 2 and 3, as well as extending the Loan Term."
    assert core.guardrail_violation(a, "MANUAL REVIEW", FACTS) is None


# ------------------------------------------------------------------ found in the end-to-end CPU run
def test_cut_off_draft_is_rejected(core):
    cut = "This applicant has moderate risk. To lower their risk, they"
    assert core.guardrail_violation(cut, "MANUAL REVIEW", FACTS) == "is cut off mid-sentence"


def test_blank_inputs_are_marked_not_provided(core, applicant):
    row, _ = core.prepare_features(applicant)  # every optional input blank
    _, _, facts = core.get_shap_context(row)
    blob = " ".join(facts["raising"] + facts["lowering"]) + " " + facts["lowering_text"]
    for f in core.OPTIONAL_INPUTS:
        if core.label(f) in blob:
            assert f"{core.label(f)} (not provided)" in blob


# ------------------------------------------------------------------ drafts from the live ZeroGPU Space
LIVE_FACTS = {"actionable": []}


@pytest.mark.parametrize("text", [
    "The risk level is low because the overall risk level is low, and factors like Credit Bureau Score 2 and "
    "Credit Bureau Score 3 lower the risk.",
    "This application is strong because it has a low overall risk level and factors that lower risk, such as "
    "Credit Bureau Score 2 and Credit Bureau Score 3. The loan term is within acceptable limits.",
    "The application is strong with low overall risk and improved by Credit Bureau Scores 2 and 3. External credit "
    "bureau scores are primary inputs.",
])
def test_live_descriptive_drafts_pass_for_approved(core, text):
    assert core.guardrail_violation(text, "AUTO-APPROVE", LIVE_FACTS) is None


@pytest.mark.parametrize("text,reason", [
    ("The application is strong with low overall risk. To further improve approval odds, consider increasing the "
     "Goods Price, shortening the Loan Term (Months), and reducing the Loan Amount.", "advises an applicant who needs no changes"),
    ("This applicant is eligible for manual review as their overall risk level is low.", "states the decision"),
    ("The applicant has a low overall risk level but can improve their approval odds by reducing the loan term, "
     "increasing the goods price, and ensuring favorable credit bureau scores.", "advises an applicant who needs no changes"),
    ("The factors weighing most heavily are Goods Price and the external credit bureau scores (EXT_SOURCE_1/2/3).",
     "quotes a number"),
    ("The risk level of this applicant is high.", "names the wrong risk level"),
])
def test_live_bad_drafts_still_rejected(core, text, reason):
    assert core.guardrail_violation(text, "AUTO-APPROVE", LIVE_FACTS) == reason


def test_policy_has_no_raw_feature_names(core):
    assert not any("EXT_SOURCE" in d.page_content for d in core.POLICY_DOCS)

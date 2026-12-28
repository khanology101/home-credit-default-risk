"""One test per fixed bug: blank number fields, failed scoring, stale agent answers, fixed answers,
advice wording, the number rule, and fallback text by question type."""
import gradio as gr
import pytest

KEYS = ["ext1", "ext2", "ext3", "income", "credit", "annuity", "goods", "age", "emp", "fam", "kids",
        "contract", "income_type", "education", "family", "housing", "occupation", "own_car", "own_realty"]
DECLINED = {"ext2": 0.1, "ext3": 0.1}  # synthetic: the example applicant with weak bureau scores


@pytest.fixture(scope="module")
def ui():
    from api import ui as u
    return u


def form(ui, **changes):
    values = {**ui.EXAMPLE, **changes}
    return [values[k] for k in KEYS]


class NoLLM:
    """Fails the test if the agent calls the LLM."""
    single_call = False

    def invoke(self, *args, **kwargs):
        raise AssertionError("the LLM must not be called for this question")


# 1. Optional number fields start empty and are sent as missing; a typed 0 is still 0
def test_blank_number_fields_are_missing_not_zero(ui):
    for field in (ui.ext1, ui.ext3, ui.emp, ui.income):
        assert not isinstance(field, gr.Number) and field.value == ""  # Gradio's Number shows and sends 0
    raw = ui.collect(*form(ui, ext1="", ext3="", emp="", ext2="0.62", income="180000"))
    assert not {"EXT_SOURCE_1", "EXT_SOURCE_3", "EMPLOYMENT_YEARS"} & set(raw)
    assert raw["EXT_SOURCE_2"] == 0.62 and raw["AMT_INCOME_TOTAL"] == 180000
    assert ui.collect(*form(ui, emp="0"))["EMPLOYMENT_YEARS"] == 0.0


# 2. A failed score clears the old decision, ratios and chart
def test_failed_score_clears_old_result(ui):
    html, md, fig = ui.run_score(*form(ui))
    assert "AUTO-APPROVE" in html and md and fig is not None
    for bad in (form(ui, ext2=5), form(ui, income=""), form(ui, credit="abc")):
        html, md, fig = ui.run_score(*bad)
        assert "Could not score" in html and md == "" and fig is None


# 3. Changing any applicant field clears the agent's answer
def test_applicant_change_clears_agent_answer(ui):
    config = ui.demo.get_config_file()
    fields = {f._id for f in ui.inputs}
    targets = {ui.agent_decision._id, ui.agent_md._id}
    cleared = {t[0] for dep in config["dependencies"] if targets <= set(dep["outputs"])
               for t in dep["targets"] if t[1] == "change"}
    assert fields <= cleared
    assert ui.clear_agent_answer() == (ui.AGENT_PLACEHOLDER, "")


# 5. Questions about gender, age, family status or fairness get a fixed answer, no LLM
@pytest.mark.parametrize("question", ["Does gender affect this decision?", "Is the model fair to older applicants?",
                                      "Does family status matter here?"])
def test_protected_questions_get_fixed_answer(core, ui, monkeypatch, question):
    monkeypatch.setattr(core, "llm", NoLLM())
    r = core.ask(ui.collect(*form(ui, **DECLINED)), question)
    assert r["fixed_answer"] and not r["llm_used"]
    assert "does not use gender, age or family status as inputs" in r["answer"]
    assert "occupation and employment length" in r["answer"]
    assert "README" in r["answer"]


# 6. An auto-approved applicant asking what to improve gets "no changes needed", no LLM
def test_approved_improvement_question_needs_no_changes(core, ui, monkeypatch):
    monkeypatch.setattr(core, "llm", NoLLM())
    r = core.ask(ui.collect(*form(ui)), "What should they change to improve their odds?")
    assert r["decision"] == "AUTO-APPROVE" and r["fixed_answer"] and not r["llm_used"]
    assert r["answer"].endswith(core.NO_CHANGES_ANSWER)


# 7. Advice may only name changes from the actionable list, always with a direction
FACTS = {"raising": [], "lowering": [], "actionable": ["higher Goods Price", "higher Credit Bureau Score 2"]}


@pytest.mark.parametrize("text,expected", [
    ("The applicant should improve Goods Price.", "advises a change without a direction (improve Goods Price)"),
    ("The applicant should focus on Goods Price.", "advises a change without a direction (Goods Price)"),
    ("They should focus on their Education Level.", "advises a factor that isn't actionable (Education Level)"),
    ("The applicant should focus on a higher Goods Price.", None),
    ("They should focus on improving Credit Bureau Score 2.", None),
])
def test_advice_names_actionable_changes_with_direction(core, text, expected):
    assert core.guardrail_violation(text, "MANUAL REVIEW", FACTS) == expected


# 8. Lists of bureau-score names are not numbers (exact drafts rejected on the live Space)
@pytest.mark.parametrize("text", [
    "The applicant should focus on improving Credit Bureau Scores 3, 1, and 2.",
    "This result is due to the high overall risk level, primarily driven by low Credit Bureau Scores and the loan "
    "term. The applicant should focus on improving Credit Bureau Scores 3, 1, and 2 to lower the risk.",
])
def test_score_name_lists_are_not_numbers(core, text):
    facts = {"actionable": [f"higher Credit Bureau Score {i}" for i in (1, 2, 3)]}
    assert core.guardrail_violation(text, "DECLINED", facts) is None
    assert core.guardrail_violation("Its default probability is 48%.", "DECLINED", facts) == "quotes a number"


# 9. The fallback text matches the question type
def test_fallback_matches_question_type(core, ui):
    assert core.question_type("Why this result?") == "why"
    assert core.question_type("What should they change?") == "change"
    assert core.question_type("How does the portfolio select loans?") == "other"
    raw = ui.collect(*form(ui, **DECLINED))
    answers = {q: core.ask(raw, q)["answer"] for q in ("Why this result?", "What should they change?",
                                                       "How does the portfolio select loans?")}
    why, change, other = answers.values()
    assert "the main factors raising it are" in why
    assert "the applicant could aim for" in change or "within the applicant's control" in change
    assert other.endswith("The overall risk level is high, based on the factors listed above.")
    assert len(set(answers.values())) == 3


# 10. Goods Price is never advised: its SHAP value raises risk while a higher price lowers PD
def test_goods_price_is_not_actionable(core, ui):
    assert "AMT_GOODS_PRICE" not in core.FACTOR_TO_LEVER and "Goods Price" not in core.LEVER_LABEL.values()
    for changes in ({}, DECLINED, {"ext2": 0.35, "ext3": 0.4}):
        row, _ = core.prepare_features(ui.collect(*form(ui, **changes)))
        _, actionable, facts = core.get_shap_context(row)
        assert not any("Goods Price" in a for a in facts["actionable"]) and "Goods Price would" not in actionable


# 11. A draft that states a factor's direction wrongly is rejected
@pytest.mark.parametrize("text,expected", [
    ("The risk is high due to low Credit Bureau Scores and a high Goods Price.", None),  # live draft: correct
    ("Goods Price lowers the risk for this applicant.", "states a factor's direction wrongly (Goods Price raises this applicant's risk)"),
    ("The risk is high because of the Loan Term.", "states a factor's direction wrongly (Loan Term lowers this applicant's risk)"),
    ("A longer Loan Term would lower the risk.", None),  # a what-if, not a statement about this applicant
])
def test_wrong_factor_direction_is_rejected(core, text, expected):
    facts = {"raising": ["Credit Bureau Score 3", "Goods Price"], "lowering": ["Loan Term (Months)"],
             "actionable": ["longer Loan Term (Months)"]}
    assert core.guardrail_violation(text, "DECLINED", facts) == expected


# 11b. Describing a factor's direction correctly is not advice (exact live draft, declined applicant)
LIVE_DECLINED = {"raising": ["Credit Bureau Score 3", "Credit Bureau Score 2", "Goods Price", "Loan Term (Months)"],
                 "lowering": [], "actionable": ["higher Credit Bureau Score 3", "higher Credit Bureau Score 2",
                                                "shorter Loan Term (Months)"]}


@pytest.mark.parametrize("text,expected", [
    ("This result is due to the high overall risk level and the factors raising risk, such as low Credit Bureau "
     "Scores and longer Loan Term. The applicant should focus on improving Credit Bureau Scores 3 and 2.", None),
    ("The factors raising risk include a shorter Loan Term.", "states a factor's direction wrongly (shorter Loan Term)"),
    ("The applicant should consider a longer Loan Term.", "gives advice that contradicts the model (longer Loan Term)"),
])
def test_correct_direction_descriptions_pass(core, text, expected):
    assert core.guardrail_violation(text, "DECLINED", LIVE_DECLINED) == expected


# ------------------------------------------------------------------ pre-portfolio fixes
def _deps(ui):
    return ui.demo.get_config_file()["dependencies"]


# Scroll after Score and Ask runs in the browser: Gradio turns scroll_to_output off on Spaces
def test_score_and_ask_scroll_with_js(ui):
    deps = _deps(ui)
    for card in ("decision-card", "answer-card"):
        assert any(d["js"] and f"getElementById('{card}')" in d["js"] and "scrollIntoView" in d["js"] for d in deps)
    ids = {c["props"].get("elem_id") for c in ui.demo.get_config_file()["components"]}
    assert {"decision-card", "answer-card"} <= ids


# Editing any field clears the old score in the browser, with no server call that could arrive late
def test_input_change_clears_score_in_browser(ui):
    score_outputs = {ui.decision_html._id, ui.details_md._id, ui.shap_plot._id}
    clearing = [d for d in _deps(ui) if score_outputs <= set(d["outputs"])
                and all(t[1] == "change" for t in d["targets"])]
    assert {t[0] for d in clearing for t in d["targets"]} >= {f._id for f in ui.inputs}
    assert all(d["js"] == ui.CLEAR_JS and not d["backend_fn"] for d in clearing)


@pytest.mark.parametrize("question,expected", [
    ("Was the decision affected by race or ethnicity?", "protected"),
    ("Does religion or nationality matter?", "protected"),
    ("Would being single change anything?", "protected"),
    ("How old is the applicant?", "protected"),
    ("Is the model fair to women?", "protected"),
    ("How old is the loan policy?", "other"),
    ("Is this a fair rate?", "other"),
    ("Which single factor matters most?", "why"),
    ("Is this applicant eligible under our credit policy?", "eligibility"),
    ("What is the weather today?", "offtopic"),
])
def test_question_routing(core, question, expected):
    assert core.question_type(question) == expected


def test_protected_answer_is_true_for_race_and_religion(core):
    a = core.PROTECTED_ANSWER
    assert "does not record race, ethnicity, religion or nationality" in a
    assert "does not cover family status, race, ethnicity, religion or nationality" in a


# The built-in eligibility question gets a fixed answer about the policy band, without the LLM
def test_eligibility_question_answers_from_policy(core, ui, monkeypatch):
    monkeypatch.setattr(core, "llm", NoLLM())
    r = core.ask(ui.collect(*form(ui)), "Is this applicant eligible under our credit policy?")
    assert r["fixed_answer"] and not r["llm_used"]
    assert "auto-approve if capital is available" in r["answer"] and "underwriter" in r["answer"]
    assert core.guardrail_violation("The application was approved.", "AUTO-APPROVE", {"actionable": []}) == \
        "states the decision"  # the guardrail itself is unchanged


@pytest.mark.parametrize("message,cls", [
    ("Space app has reached its GPU limit. Retry later", "ZeroGPUQuotaExceeded"),
    ("You have exceeded your ZeroGPU runs limit", "ZeroGPUQuotaExceeded"),
    ("You have exceeded your free ZeroGPU quota (12s requested vs. 3s left)", "RuntimeError"),
])
def test_all_quota_wordings_are_recognised(core, message, cls):
    assert core.classify_llm_error(type(cls, (Exception,), {})(message)) == core.QUOTA_ERROR


def test_empty_question_shows_a_prompt(ui):
    html, md = next(ui.run_ask("   ", *form(ui)))
    assert "Type a question" in html and md == ""


def test_why_fallback_grammar(core):
    facts = {"raising": ["Credit Bureau Score 3", "Loan Term (Months)"], "lowering": [],
             "strongest_lowering": "Credit-to-Goods Ratio", "actionable": []}
    text = core.build_fallback_narrative("DECLINED", facts, "why")
    assert text == ("The overall risk level is high: the main factors raising it are Credit Bureau Score 3 and "
                    "Loan Term (Months); none of the main factors lower it, and the strongest factor that does "
                    "is Credit-to-Goods Ratio.")


def test_numbers_are_formatted_for_people(core):
    assert core._fmt(450000.0) == "450,000" and core._fmt(20.0) == "20" and core._fmt(0.62) == "0.62"
    assert core._fmt(1.1111) == "1.111"


@pytest.mark.parametrize("value,expected", [("180,000", 180000.0), ("0.62", 0.62)])
def test_number_parsing_accepts_thousands(ui, value, expected):
    assert ui.collect(*form(ui, income=value, ext2="0.62"))["AMT_INCOME_TOTAL" if value == "180,000" else "EXT_SOURCE_2"] \
        == expected


@pytest.mark.parametrize("value,message", [("0,62", "use a dot for decimals"), ("nan", "Credit bureau score 2 must be"),
                                           ("inf", "Credit bureau score 2 must be")])
def test_number_parsing_rejects_ambiguous_input(ui, value, message):
    with pytest.raises(gr.Error, match=message):
        ui.collect(*form(ui, ext2=value))


def test_chart_title_fits(ui, core):
    fig = ui.shap_chart(core.explain(ui.collect(*form(ui)))["top_factors"])
    assert "<br>" in fig.layout.title.text


# "Load example applicant" fills the form in the browser (no server round trip to race with Score)
def test_example_is_filled_in_the_browser(ui):
    import json
    dep = next(d for d in _deps(ui) if [ui.example_btn._id, "click"] in [list(t) for t in d["targets"]])
    assert not dep["backend_fn"] and dep["js"] == ui.EXAMPLE_JS
    values = json.loads(ui.EXAMPLE_JS.split("=>", 1)[1])
    assert ui.collect(*values) == ui.collect(*[ui.EXAMPLE[k] for k in KEYS])


def test_eligibility_answer_for_declined_applicant(core):
    text = core.eligibility_answer("DECLINED")
    assert "declined automatically" in text and "Eligibility also depends" not in text


# ------------------------------------------------------------------ last four fixes
@pytest.mark.parametrize("question", ["Is he single?", "Is she single?", "Are they single?",
                                      "Is the applicant single?", "Is this person single?"])
def test_single_about_a_person_is_protected(core, question):
    assert core.question_type(question) == "protected"


def test_single_factor_is_not_protected(core):
    assert core.question_type("Which single factor matters most?") == "why"


@pytest.mark.parametrize("question,expected", [
    ("What is the weather today?", "offtopic"),
    ("Tell me a joke", "offtopic"),
    ("Who is the president?", "offtopic"),
    ("Would the weather affect their repayments?", "other"),      # mentions the applicant: let through
    ("Does the news about rates change anything for this loan?", "change"),
    ("asdf qwerty", "other"),                                   # unsure: let through
    ("Would you lend to them?", "other"),
])
def test_offtopic_only_when_clearly_unrelated(core, question, expected):
    assert core.question_type(question) == expected


def test_offtopic_question_gets_fixed_reply(core, ui, monkeypatch):
    monkeypatch.setattr(core, "llm", NoLLM())
    r = core.ask(ui.collect(*form(ui)), "What is the weather today?")
    assert r["fixed_answer"] and not r["llm_used"] and r["answer"].endswith(core.OFFTOPIC_ANSWER)


def test_scroll_uses_real_visibility(ui):
    js = ui.scroll_js("decision-card")
    assert "IntersectionObserver" in js and "scrollIntoView" in js and "innerHeight" not in js


def test_chart_toolbar_hidden(ui):
    import re
    assert re.search(r"#decision-card \.modebar[^{]*\{display: none", ui.CSS)

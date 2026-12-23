"""Gradio UI: Dashboard, Scorer and AI Agent tabs. Calls api/core.py directly."""
import gradio as gr
import plotly.graph_objects as go

from api import core

D = core.DEFAULTS
CAT = core.CATEGORIES

BADGE_COLORS = {
    "AUTO-APPROVE": ("#dcfce7", "#166534"),
    "MANUAL REVIEW": ("#fef9c3", "#854d0e"),
    "SENIOR REVIEW": ("#ffedd5", "#9a3412"),
    "DECLINED": ("#fee2e2", "#991b1b"),
}

SAMPLE_QUESTIONS = [
    "What is the risk level of this applicant and why?",
    "What would the applicant need to change to improve their approval odds?",
    "Is this applicant eligible under our credit policy?",
    "Which factors weigh most heavily on this decision?",
]


NOT_PROVIDED = "Not provided"
FIELD_NAMES = {
    "EXT_SOURCE_1": "Credit bureau score 1", "EXT_SOURCE_2": "Credit bureau score 2",
    "EXT_SOURCE_3": "Credit bureau score 3", "AMT_INCOME_TOTAL": "Monthly income (assumed unit)", "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Loan annuity", "AMT_GOODS_PRICE": "Goods price", "EMPLOYMENT_YEARS": "Employment (years)",
    "NAME_CONTRACT_TYPE": "Contract type", "NAME_INCOME_TYPE": "Income type", "NAME_EDUCATION_TYPE": "Education",
    "NAME_HOUSING_TYPE": "Housing", "OCCUPATION_TYPE": "Occupation", "FLAG_OWN_CAR": "Owns a car",
    "FLAG_OWN_REALTY": "Owns property",
}

# Synthetic example for "Load example applicant": made-up values, not a row from the dataset
EXAMPLE = dict(ext1=None, ext2=0.62, ext3=0.55, income=180000, credit=500000, annuity=25000, goods=450000,
               age=None, emp=6, fam=None, kids=None, contract="Cash loans", income_type="Working",
               education="Secondary / secondary special", family=NOT_PROVIDED, housing="House / apartment",
               occupation="Laborers", own_car="No", own_realty="Yes")


def field_label(feature: str, text: str = "") -> str:
    name = FIELD_NAMES.get(feature, feature) + text
    if feature in core.REQUIRED_INPUTS:
        return f"{name} (required)"
    return f"{name} (optional)" if feature in core.OPTIONAL_INPUTS else name


def used(feature: str) -> bool:
    """Only show inputs the loaded model actually uses."""
    return feature in core.FEATURE_COLS


def badge(decision: str, pd_pct: str) -> str:
    bg, fg = BADGE_COLORS[decision]
    return (f"<div style='display:flex;align-items:center;gap:16px'>"
            f"<span style='background:{bg};color:{fg};padding:6px 16px;border-radius:999px;"
            f"font-weight:700'>{decision}</span>"
            f"<span style='font-size:1.6em;font-weight:700'>{pd_pct}</span>"
            f"<span style='opacity:.7'>probability of default</span></div>")


def collect(ext1, ext2, ext3, income, credit, annuity, goods, age, emp_years,
            fam, children, contract, income_type, education, family, housing,
            occupation, own_car, own_realty) -> dict:
    """Form values -> feature dict. Blank fields and "Not provided" are left out, so the model
    receives them as missing; fields the loaded model doesn't use are dropped."""
    def yes_no(feature, v):
        return None if v in (None, NOT_PROVIDED) else CAT[feature]["Y" if v == "Yes" else "N"]

    def cat(feature, v):
        return None if v in (None, NOT_PROVIDED) else CAT[feature][v]

    car = yes_no("FLAG_OWN_CAR", own_car)
    values = {
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": goods,
        "AGE_YEARS": age, "EMPLOYMENT_YEARS": emp_years,
        "CNT_FAM_MEMBERS": fam, "CNT_CHILDREN": children,
        "NAME_CONTRACT_TYPE": cat("NAME_CONTRACT_TYPE", contract),
        "NAME_INCOME_TYPE": cat("NAME_INCOME_TYPE", income_type),
        "NAME_EDUCATION_TYPE": cat("NAME_EDUCATION_TYPE", education),
        "NAME_FAMILY_STATUS": cat("NAME_FAMILY_STATUS", family),
        "NAME_HOUSING_TYPE": cat("NAME_HOUSING_TYPE", housing),
        "OCCUPATION_TYPE": cat("OCCUPATION_TYPE", occupation),
        "FLAG_OWN_CAR": car, "HAS_CAR": car,
        "FLAG_OWN_REALTY": yes_no("FLAG_OWN_REALTY", own_realty),
    }
    missing = [FIELD_NAMES.get(f, f) for f in core.REQUIRED_INPUTS if values.get(f) is None]
    if missing:
        raise gr.Error(f"Required: {', '.join(missing)}.")
    # AGE_YEARS / EMPLOYMENT_YEARS also drive DAYS_BIRTH / DAYS_EMPLOYED, so keep them if either is used
    keep = lambda f: used(f) or (f == "AGE_YEARS" and used("DAYS_BIRTH")) or \
        (f == "EMPLOYMENT_YEARS" and used("DAYS_EMPLOYED"))  # noqa: E731
    return {f: v for f, v in values.items() if v is not None and keep(f)}


def shap_chart(factors: list[dict]) -> go.Figure:
    factors = list(reversed(factors))  # largest at the top
    fig = go.Figure(go.Bar(
        x=[f["shap_value"] for f in factors],
        y=[core.label(f["feature"]) for f in factors],
        orientation="h",
        marker_color=["#dc2626" if f["shap_value"] > 0 else "#16a34a" for f in factors],
        customdata=["missing" if f["feature_value"] is None else f"{f['feature_value']:.4g}" for f in factors],
        hovertemplate="%{y}<br>value: %{customdata}<br>SHAP: %{x:+.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=30, b=10),
        title="Red raises default risk, green lowers it (SHAP, log-odds)",
        title_font_size=13, xaxis_title=None,
    )
    return fig


def run_score(*inputs):
    try:
        raw = collect(*inputs)
        s = core.score(raw)
        e = core.explain(raw)
    except core.InputError as err:
        raise gr.Error(str(err))
    d = s["derived"]
    names = {"CREDIT_INCOME_RATIO": ("Credit-to-income", "{:.2f}"),
             "ANNUITY_INCOME_RATIO": ("Annuity-to-income", "{:.3f}"),
             "CREDIT_GOODS_RATIO": ("Credit-to-goods", "{:.3f}"),
             "LOAN_TERM_MONTHS": ("Loan term (credit ÷ annuity)", "{:.1f}"),
             "INCOME_PER_PERSON": ("Income per family member", "{:,.0f}")}
    details = "| Ratio (computed from your inputs) | Value |\n|---|---|\n" + "\n".join(
        f"| {names[k][0]} | {'missing' if v is None else names[k][1].format(v)} |" for k, v in d.items())
    if s["warnings"]:
        details += "\n\n**Notes:** " + "; ".join(s["warnings"])
    return badge(s["decision"], s["default_probability_pct"]), details, shap_chart(e["top_factors"])


def run_ask(question, *inputs):
    """Streams the LangGraph run: the deterministic result appears as soon as the applicant is
    scored, then each LLM draft and guardrail decision, then the final answer."""
    if not question or not question.strip():
        raise gr.Error("Enter a question first.")
    try:
        steps = core.ask_stream(collect(*inputs), question[:1000])
        for state in steps:
            data = state["applicant_data"]
            if not data:
                continue
            decision, prob = data["decision"], data["default_probability"]
            bullets = "\n".join(
                f"- {'🔺' if 'INCREASES' in l else '🔻'} {l.strip().lstrip('- ')}"
                for l in state["shap_context"].split("\n")[1:])
            fact = core.build_fact_sentence(decision, prob, state["shap_context"])

            # Draft events come from draft_log, so drafts made inside one GPU call all show up
            trace = [f"Draft {d['attempt']} rejected by guardrail: *{d['violation']}*"
                     for d in state.get("draft_log", []) if d["violation"] and d["violation"] != "was empty"]
            if state.get("retry_skipped"):
                trace.append("retry skipped: not enough time before the limit")
            if state.get("llm_error"):
                trace.append(f"LLM unavailable: {state['llm_error']}")
            if state["answer"]:
                narrative = state["answer"].split("\n\n", 1)[-1][len(fact):].strip()
                source = (f"Narrative written by the local LLM ({core.LLM_NAME})" if state["llm_used"]
                          else "Narrative from the deterministic fallback (LLM unavailable or its drafts failed the guardrails)")
                body = f"{fact} {narrative}\n\n<sub>{source}</sub>"
            else:
                body = f"{fact}\n\n⏳ *Agent is {'writing a narrative' if core.llm else 'finishing'}…*"
            log = ("\n\n<sub>" + " · ".join(trace) + "</sub>") if trace else ""
            yield badge(decision, prob), (f"### Agent answer\n{body}{log}\n\n"
                                          f"### SHAP context passed to the agent\n{bullets}")
    except core.InputError as err:
        raise gr.Error(str(err))


def portfolio_md() -> str:
    try:
        p = core.portfolio_summary()
    except core.PortfolioUnavailable as e:
        return f"## Portfolio (CPLEX optimization)\n_{e}_\n"
    except Exception as e:
        return f"## Portfolio (CPLEX optimization)\n_Portfolio results could not be read ({type(e).__name__})._\n"
    a, rob, bt = p["assumptions"], p["robustness"], p["backtest"]
    pub = p["caps"][p["published_cap"]]
    units = lambda v: f"{v / 1e6:.2f}M"  # noqa: E731

    def binding(c):
        names = [n for k, n in (("budget_binding", "budget"), ("cap_binding", "per-loan cap"),
                                ("min_loans_binding", "minimum 20 loans"), ("pd_limit_binding", "35% PD limit"))
                 if c.get(k)]
        return ", ".join(names) or "none"

    rows = "\n".join(
        f"| {k}{' (published)' if k == p['published_cap'] else ''} | {c['loans_selected']} | {units(c['capital_deployed'])} "
        f"({c['budget_used_share']:.0%}) | {c['expected_annualised_return_effective']:.2%} | {c['avg_predicted_pd']:.2%} | "
        f"{binding(c)} |"
        for k, c in sorted(p["caps"].items(), key=lambda kv: -kv[1]["per_loan_cap_share"]))
    r = rob["expected_annualised_return_effective"]
    stale = "" if p.get("matches_deployed_model") else \
        "\n> These results were computed with a different model than the one being served.\n"
    return f"""## Portfolio (CPLEX optimization)
{stale}
Budget {units(a['budget'])} across {a['candidates']} candidate loans, per-loan cap {p['published_cap']} of budget.
Amounts are in the dataset's currency units (unspecified).

| Loans selected | Capital deployed | Expected annualised return* | Average predicted PD |
|---|---|---|---|
| **{pub['loans_selected']}** of {a['candidates']} | **{units(pub['capital_deployed'])}** | **{pub['expected_annualised_return_effective']:.2%}** | **{pub['avg_predicted_pd']:.2%}** |

\\* Effective annual rate, before funding and operating costs; the loans themselves are priced at
{a['loan_rate_nominal_annual']:.0%} nominal = {a['loan_rate_effective_annual']:.2%} effective. Over {rob['samples']} other
random candidate samples it ranged {r['p5']:.2%} to {r['p95']:.2%} (5th to 95th percentile, median {r['median']:.2%}).

| Per-loan cap | Loans | Capital used | Expected annualised return* | Avg predicted PD | Binding constraints |
|---|---|---|---|---|---|
{rows}

**Backtest:** across the {bt['distinct_loans']:,} distinct loans selected in those samples, predicted default
{bt['avg_predicted_pd']:.2%}, actual {bt['actual_default_rate']:.2%} ({bt['defaults']} defaults; 95% interval
{bt['actual_default_rate_95ci'][0]:.2%} to {bt['actual_default_rate_95ci'][1]:.2%}).

<sub>Assumptions: monthly instalments amortise each loan at {a['loan_rate_nominal_annual']:.0%}; a defaulting loan pays
nothing and recovers {1 - a['loss_given_default']:.0%} of principal at month {a['recovery_month']}; PD read as
lifetime default probability; objective = total expected profit.</sub>
"""


def dashboard_md() -> str:
    m = core.METRICS
    bands = "\n".join(
        f"| {b} | {v['share']:.1%} | {v['mean_predicted_pd']:.1%} | {v['actual_default_rate']:.1%} |"
        for b, v in m["decision_bands"].items())
    return f"""
{portfolio_md()}
## Champion model (XGBoost, {m['n_features']} features, {m['n_trees']} trees, hold-out n={m['test_size']:,})
| AUC-ROC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|
| {m['auc_roc']} | {m['gini']} | {m['ks']} | {m['pr_auc']} | {m['brier']} |

**Calibration:** mean predicted PD {m['mean_predicted_pd']:.2%} vs actual default rate {m['actual_default_rate']:.2%}.

| Policy band | Share of applicants | Mean predicted PD | Actual default rate |
|---|---|---|---|
{bands}

**AI agent:** {core.agent_status}
"""


with gr.Blocks(title="Credit Decisioning System", analytics_enabled=False) as demo:
    gr.Markdown("# Credit Decisioning System\nXGBoost scoring · SHAP explanations · "
                "CPLEX portfolio optimization · LangGraph RAG agent on a local open-weights LLM")

    with gr.Tab("Dashboard"):
        dash = gr.Markdown()
        gr.Button("Refresh", size="sm").click(dashboard_md, outputs=dash, api_name="dashboard", api_visibility="undocumented")

    with gr.Tab("Scorer"):
        gr.Markdown("Fields marked *required* must be filled in: they are present in over 99.5% of "
                    "training applications. "
                    + ("Optional fields left blank are passed to the model as missing values. "
                       if core.NATIVE_MISSING else
                       "Blank fields, and fields not shown, use typical values from the training data. ")
                    + "Ratios are computed from the amounts you enter.")
        with gr.Row():
            with gr.Column():
                with gr.Group():
                    ext1 = gr.Number(None, label=field_label("EXT_SOURCE_1", ", 0-1"), minimum=0, maximum=1, step=0.01)
                    ext2 = gr.Number(None, label=field_label("EXT_SOURCE_2", ", 0-1"), minimum=0, maximum=1, step=0.01)
                    ext3 = gr.Number(None, label=field_label("EXT_SOURCE_3", ", 0-1"), minimum=0, maximum=1, step=0.01)
                with gr.Row():
                    income = gr.Number(None, label=field_label("AMT_INCOME_TOTAL"), minimum=1)
                    credit = gr.Number(None, label=field_label("AMT_CREDIT"), minimum=1)
                with gr.Row():
                    annuity = gr.Number(None, label=field_label("AMT_ANNUITY"), minimum=1)
                    goods = gr.Number(None, label=field_label("AMT_GOODS_PRICE"), minimum=1)
                with gr.Row():
                    age = gr.Number(None, label="Age (years)", minimum=18, maximum=100,
                                    visible=used("AGE_YEARS") or used("DAYS_BIRTH"))
                    emp = gr.Number(None, label=field_label("EMPLOYMENT_YEARS"), minimum=0, maximum=60,
                                    info="Leave blank if not currently employed (pensioner or unemployed); "
                                         "that is what a blank meant in the training data.")
                with gr.Row():
                    fam = gr.Number(None, label="Family members", minimum=1, maximum=20, precision=0,
                                    visible=used("CNT_FAM_MEMBERS"))
                    kids = gr.Number(None, label="Children", minimum=0, maximum=19, precision=0,
                                     visible=used("CNT_CHILDREN"))
                with gr.Accordion("Applicant profile", open=False):
                    def choice(feature, label):
                        return gr.Dropdown([NOT_PROVIDED] + [c for c in CAT.get(feature, {}) if c != "MISSING"],
                                           value=NOT_PROVIDED, label=field_label(feature) if used(feature) else label,
                                           visible=used(feature))
                    contract = choice("NAME_CONTRACT_TYPE", "Contract type")
                    income_type = choice("NAME_INCOME_TYPE", "Income type")
                    education = choice("NAME_EDUCATION_TYPE", "Education")
                    family = choice("NAME_FAMILY_STATUS", "Family status")
                    housing = choice("NAME_HOUSING_TYPE", "Housing")
                    occupation = choice("OCCUPATION_TYPE", "Occupation")
                    own_car = gr.Radio(["Yes", "No", NOT_PROVIDED], value=NOT_PROVIDED,
                                       label=field_label("FLAG_OWN_CAR"), visible=used("FLAG_OWN_CAR"))
                    own_realty = gr.Radio(["Yes", "No", NOT_PROVIDED], value=NOT_PROVIDED,
                                          label=field_label("FLAG_OWN_REALTY"), visible=used("FLAG_OWN_REALTY"))
                with gr.Row():
                    example_btn = gr.Button("Load example applicant", size="sm")
                    score_btn = gr.Button("Score applicant", variant="primary")
                gr.Markdown("<sub>The example is synthetic: made-up values, not a real applicant.</sub>")
            with gr.Column():
                decision_html = gr.HTML()
                details_md = gr.Markdown()
                shap_plot = gr.Plot()

    inputs = [ext1, ext2, ext3, income, credit, annuity, goods, age, emp, fam, kids,
              contract, income_type, education, family, housing, occupation, own_car, own_realty]
    score_btn.click(run_score, inputs, [decision_html, details_md, shap_plot], api_name="score", api_visibility="undocumented")
    example_btn.click(lambda: [EXAMPLE[k] for k in ("ext1", "ext2", "ext3", "income", "credit", "annuity", "goods",
                                                    "age", "emp", "fam", "kids", "contract", "income_type",
                                                    "education", "family", "housing", "occupation", "own_car",
                                                    "own_realty")],
                      outputs=inputs, api_name="example", api_visibility="undocumented")

    with gr.Tab("AI Agent"):
        gr.Markdown("The agent uses the applicant entered on the **Scorer** tab. It retrieves "
                    "relevant credit policy (FAISS), reads the SHAP factors, and a local LLM "
                    "adds narrative inside guardrails. The decision appears at once; the narrative "
                    "takes about 30 s on the free CPU.")
        question = gr.Textbox(SAMPLE_QUESTIONS[0], label="Question", lines=2, max_length=1000)
        gr.Examples([[q] for q in SAMPLE_QUESTIONS], inputs=question, label="Sample questions")
        ask_btn = gr.Button("Ask agent", variant="primary")
        agent_decision = gr.HTML()
        agent_md = gr.Markdown()
        ask_btn.click(run_ask, [question] + inputs, [agent_decision, agent_md],
                      concurrency_limit=1, api_name="ask", api_visibility="undocumented")

    demo.load(dashboard_md, outputs=dash)

demo.queue(max_size=20)

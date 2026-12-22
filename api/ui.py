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


def code_to_label(feature: str) -> str:
    code = int(D[feature])
    return next(lbl for lbl, c in CAT[feature].items() if c == code)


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
    car = CAT["FLAG_OWN_CAR"]["Y" if own_car == "Yes" else "N"]
    return {
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": goods,
        "AGE_YEARS": age, "EMPLOYMENT_YEARS": emp_years,
        "CNT_FAM_MEMBERS": fam, "CNT_CHILDREN": children,
        "NAME_CONTRACT_TYPE": CAT["NAME_CONTRACT_TYPE"][contract],
        "NAME_INCOME_TYPE": CAT["NAME_INCOME_TYPE"][income_type],
        "NAME_EDUCATION_TYPE": CAT["NAME_EDUCATION_TYPE"][education],
        "NAME_FAMILY_STATUS": CAT["NAME_FAMILY_STATUS"][family],
        "NAME_HOUSING_TYPE": CAT["NAME_HOUSING_TYPE"][housing],
        "OCCUPATION_TYPE": CAT["OCCUPATION_TYPE"][occupation],
        "FLAG_OWN_CAR": car, "HAS_CAR": car,
        "FLAG_OWN_REALTY": CAT["FLAG_OWN_REALTY"]["Y" if own_realty == "Yes" else "N"],
    }


def shap_chart(factors: list[dict]) -> go.Figure:
    factors = list(reversed(factors))  # largest at the top
    fig = go.Figure(go.Bar(
        x=[f["shap_value"] for f in factors],
        y=[core.label(f["feature"]) for f in factors],
        orientation="h",
        marker_color=["#dc2626" if f["shap_value"] > 0 else "#16a34a" for f in factors],
        customdata=[f["feature_value"] for f in factors],
        hovertemplate="%{y}<br>value: %{customdata:.4g}<br>SHAP: %{x:+.3f}<extra></extra>",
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
    details = (
        f"| Ratio (computed from your inputs) | Value |\n|---|---|\n"
        f"| Credit-to-income | {d['CREDIT_INCOME_RATIO']:.2f} |\n"
        f"| Annuity-to-income | {d['ANNUITY_INCOME_RATIO']:.3f} |\n"
        f"| Credit-to-goods | {d['CREDIT_GOODS_RATIO']:.3f} |\n"
        f"| Loan term (credit ÷ annuity) | {d['LOAN_TERM_MONTHS']:.1f} |\n"
        f"| Income per family member | {d['INCOME_PER_PERSON']:,.0f} |"
    )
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
        trace = []
        for state in steps:
            data = state["applicant_data"]
            if not data:
                continue
            decision, prob = data["decision"], data["default_probability"]
            bullets = "\n".join(
                f"- {'🔺' if 'INCREASES' in l else '🔻'} {l.strip().lstrip('- ')}"
                for l in state["shap_context"].split("\n")[1:])
            fact = core.build_fact_sentence(decision, prob, state["shap_context"])

            if state["answer"]:
                narrative = state["answer"].split("\n\n", 1)[-1][len(fact):].strip()
                source = (f"Narrative written by the local LLM ({core.LLM_NAME})" if state["llm_used"]
                          else "Narrative from the deterministic fallback (LLM unavailable or its drafts failed the guardrails)")
                body = f"{fact} {narrative}\n\n<sub>{source}</sub>"
            else:
                if state["attempts"] and state["violation"]:
                    trace.append(f"Draft {state['attempts']} rejected by guardrail: *{state['violation']}*")
                status = "retrying" if trace else ("writing a narrative" if core.llm else "finishing")
                body = f"{fact}\n\n⏳ *Agent is {status}…*"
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
    return f"""## Portfolio (CPLEX optimization, $10M budget, 500 candidate loans)
| Loans approved | Capital deployed | Return on capital | Avg default probability |
|---|---|---|---|
| **{p['loans_approved']}** of {p['loans_approved'] + p['loans_rejected']} | **${p['capital_deployed'] / 1e6:.2f}M** | **{p['return_on_capital']:.2%}** | **{p['avg_default_prob']:.2%}** |

Risk-adjusted return: ${p['total_risk_adj_return']:,.0f}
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
                "CPLEX portfolio optimization · LangGraph + Ollama RAG agent")

    with gr.Tab("Dashboard"):
        dash = gr.Markdown()
        gr.Button("Refresh", size="sm").click(dashboard_md, outputs=dash)

    with gr.Tab("Scorer"):
        gr.Markdown("Fields not shown here use typical values from the training data. "
                    "Ratios are computed from the amounts you enter.")
        with gr.Row():
            with gr.Column():
                with gr.Group():
                    ext1 = gr.Slider(0, 1, round(D["EXT_SOURCE_1"], 2), step=0.01, label="Credit bureau score 1")
                    ext2 = gr.Slider(0, 1, round(D["EXT_SOURCE_2"], 2), step=0.01, label="Credit bureau score 2")
                    ext3 = gr.Slider(0, 1, round(D["EXT_SOURCE_3"], 2), step=0.01, label="Credit bureau score 3")
                with gr.Row():
                    income = gr.Number(D["AMT_INCOME_TOTAL"], label="Annual income", minimum=1)
                    credit = gr.Number(D["AMT_CREDIT"], label="Loan amount", minimum=1)
                with gr.Row():
                    annuity = gr.Number(D["AMT_ANNUITY"], label="Loan annuity", minimum=1)
                    goods = gr.Number(D["AMT_GOODS_PRICE"], label="Goods price", minimum=1)
                with gr.Row():
                    age = gr.Number(D["AGE_YEARS"], label="Age (years)", minimum=18, maximum=100)
                    emp = gr.Number(round(D["EMPLOYMENT_YEARS"], 1), label="Employment (years)", minimum=0, maximum=60)
                with gr.Row():
                    fam = gr.Number(D["CNT_FAM_MEMBERS"], label="Family members", minimum=1, maximum=20, precision=0)
                    kids = gr.Number(D["CNT_CHILDREN"], label="Children", minimum=0, maximum=19, precision=0)
                with gr.Accordion("Applicant profile", open=False):
                    contract = gr.Dropdown(list(CAT["NAME_CONTRACT_TYPE"]), value=code_to_label("NAME_CONTRACT_TYPE"), label="Contract type")
                    income_type = gr.Dropdown(list(CAT["NAME_INCOME_TYPE"]), value=code_to_label("NAME_INCOME_TYPE"), label="Income type")
                    education = gr.Dropdown(list(CAT["NAME_EDUCATION_TYPE"]), value=code_to_label("NAME_EDUCATION_TYPE"), label="Education")
                    family = gr.Dropdown(list(CAT["NAME_FAMILY_STATUS"]), value=code_to_label("NAME_FAMILY_STATUS"), label="Family status")
                    housing = gr.Dropdown(list(CAT["NAME_HOUSING_TYPE"]), value=code_to_label("NAME_HOUSING_TYPE"), label="Housing")
                    occupation = gr.Dropdown(list(CAT["OCCUPATION_TYPE"]), value=code_to_label("OCCUPATION_TYPE"), label="Occupation")
                    own_car = gr.Radio(["Yes", "No"], value="No", label="Owns a car")
                    own_realty = gr.Radio(["Yes", "No"], value="Yes" if D["FLAG_OWN_REALTY"] else "No", label="Owns property")
                score_btn = gr.Button("Score applicant", variant="primary")
            with gr.Column():
                decision_html = gr.HTML()
                details_md = gr.Markdown()
                shap_plot = gr.Plot()

    inputs = [ext1, ext2, ext3, income, credit, annuity, goods, age, emp, fam, kids,
              contract, income_type, education, family, housing, occupation, own_car, own_realty]
    score_btn.click(run_score, inputs, [decision_html, details_md, shap_plot], api_visibility="private")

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
                      concurrency_limit=1, api_visibility="private")

    demo.load(dashboard_md, outputs=dash)

demo.queue(max_size=20)

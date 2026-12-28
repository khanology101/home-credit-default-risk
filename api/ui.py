"""Gradio UI: Dashboard, Scorer and AI Agent tabs. Calls api/core.py directly."""
import html
import json
import math
import re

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


EXAMPLE_KEYS = ["ext1", "ext2", "ext3", "income", "credit", "annuity", "goods", "age", "emp", "fam", "kids",
                "contract", "income_type", "education", "family", "housing", "occupation", "own_car", "own_realty"]
EXAMPLE_JS = "() => " + json.dumps(["" if EXAMPLE[k] is None else (str(EXAMPLE[k]) if isinstance(EXAMPLE[k], (int, float))
                                     else EXAMPLE[k]) for k in EXAMPLE_KEYS])


def num(label: str, info: str | None = None, visible: bool = True) -> gr.Textbox:
    """A number field that starts empty. Gradio's Number shows an untouched field as 0 and sends 0,
    which the model would read as a real 0; a blank text box is sent as missing instead."""
    return gr.Textbox("", label=label, info=info, visible=visible, max_lines=1,
                      placeholder="blank = not provided" if label.endswith("(optional)") else "")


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
    return (f"<div class='kv'><span>Decision</span>"
            f"<span class='pill' style='background:{bg};color:{fg};border-color:{fg}55'>{decision}</span></div>"
            f"<div class='kv'><span>Default probability</span><span class='big'>{pd_pct}</span></div>"
            f"<div class='muted small'>Model estimate of the probability of default.</div>")


# Scorer inputs in the order of `inputs` below, for the applicant summary on the AI Agent page
INPUT_FEATURES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_INCOME_TOTAL", "AMT_CREDIT",
                  "AMT_ANNUITY", "AMT_GOODS_PRICE", "AGE_YEARS", "EMPLOYMENT_YEARS", "CNT_FAM_MEMBERS",
                  "CNT_CHILDREN", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
                  "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]


def applicant_card(*inputs) -> str:
    """Read-only summary of what is entered on the Scorer page (never raises)."""
    items = []
    for feature, v in zip(INPUT_FEATURES, inputs):
        if v in (None, "", NOT_PROVIDED) or not (used(feature) or feature in ("AGE_YEARS", "EMPLOYMENT_YEARS")
                                                and used("DAYS_BIRTH" if feature == "AGE_YEARS" else "DAYS_EMPLOYED")):
            continue
        try:  # number fields arrive as text
            v = float(str(v).replace(",", "")) if INPUT_FEATURES.index(feature) < 11 else v
        except ValueError:
            pass
        if isinstance(v, (int, float)):
            v = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"
        items.append(f"<div><span>{FIELD_NAMES.get(feature, feature)}:</span> <b>{v}</b></div>")
    body = "".join(items) or "<div>No applicant entered yet: fill in the Scorer page or load the example.</div>"
    return f"<div class='info-card'><div class='info-title'>Current applicant (from Scorer)</div><div class='info-grid'>{body}</div></div>"


def collect(ext1, ext2, ext3, income, credit, annuity, goods, age, emp_years,
            fam, children, contract, income_type, education, family, housing,
            occupation, own_car, own_realty) -> dict:
    """Form values -> feature dict. Blank fields and "Not provided" are left out, so the model
    receives them as missing; fields the loaded model doesn't use are dropped."""
    def yes_no(feature, v):
        return None if v in (None, NOT_PROVIDED) else CAT[feature]["Y" if v == "Yes" else "N"]

    def cat(feature, v):
        return None if v in (None, NOT_PROVIDED) else CAT[feature][v]

    def number(feature, v):  # blank -> missing (never 0); a typed 0 stays 0
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        name, text = FIELD_NAMES.get(feature, feature), str(v).strip()
        if re.fullmatch(r"[+-]?\d+,\d+", text) and not re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", text):
            raise gr.Error(f"{name}: use a dot for decimals, e.g. 0.62 (got {text[:20]!r}).")
        if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", text):  # thousands separators: 180,000
            text = text.replace(",", "")
        try:
            f = float(text)
        except ValueError:
            raise gr.Error(f"{name} must be a number, got {text[:20]!r}.")
        if not math.isfinite(f):
            raise gr.Error(f"{name} must be a finite number, got {text[:20]!r}.")
        return f

    ext1, ext2, ext3 = number("EXT_SOURCE_1", ext1), number("EXT_SOURCE_2", ext2), number("EXT_SOURCE_3", ext3)
    income, credit = number("AMT_INCOME_TOTAL", income), number("AMT_CREDIT", credit)
    annuity, goods = number("AMT_ANNUITY", annuity), number("AMT_GOODS_PRICE", goods)
    age, emp_years = number("AGE_YEARS", age), number("EMPLOYMENT_YEARS", emp_years)
    fam, children = number("CNT_FAM_MEMBERS", fam), number("CNT_CHILDREN", children)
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
        marker_color=["#ef4444" if f["shap_value"] > 0 else "#22c55e" for f in factors],
        marker_cornerradius=4,
        customdata=["missing" if f["feature_value"] is None else core._fmt(f["feature_value"], f["feature"])
                    if f["feature"] in core.CATEGORIES else f"{f['feature_value']:.4g}" for f in factors],
        hovertemplate="%{y}<br>value: %{customdata}<br>SHAP: %{x:+.3f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white", height=350, margin=dict(l=10, r=10, t=50, b=10),
        title="Red raises default risk, green lowers it<br>(SHAP values, log-odds)",
        title_font=dict(size=12, color="#64748b"), font=dict(size=11, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(zeroline=True, zerolinecolor="#94a3b8", gridcolor="#e2e8f0", griddash="dash"),
        yaxis=dict(gridcolor="#e2e8f0", griddash="dash"),
    )
    return fig


def score_error(message: str) -> str:
    for feature, name in FIELD_NAMES.items():  # "EXT_SOURCE_2=5 outside ..." -> "Credit bureau score 2 = 5 outside ..."
        message = message.replace(f"{feature}=", f"{name} = ")
    return f"<div class='warn'><b>Could not score this applicant.</b> {html.escape(message)}</div>"


def run_score(*inputs):
    """Decision card, ratios and SHAP chart. On bad input all three are cleared, so an old result
    is never left next to the new inputs."""
    try:
        raw = collect(*inputs)
        s = core.score(raw)
        e = core.explain(raw)
    except (core.InputError, gr.Error) as err:
        return score_error(getattr(err, "message", None) or str(err)), "", None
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


AGENT_PLACEHOLDER = "<div class='muted'>Ask a question to see the agent's answer.</div>"


SCORE_PLACEHOLDER = "<div class='muted'>Score an applicant to see the decision.</div>"


def clear_agent_answer():
    return AGENT_PLACEHOLDER, ""


# Clears the score result and the agent's answer (decision, ratios, chart, answer badge, answer)
CLEAR_JS = f"() => [{SCORE_PLACEHOLDER!r}, '', null, {AGENT_PLACEHOLDER!r}, '']"


def scroll_js(elem_id: str) -> str:
    """Scroll a result card into view unless the visitor can already see its top and a good part of it.
    Gradio's scroll_to_output is switched off on Spaces, so this runs in the browser. On huggingface.co
    the app is a cross-origin iframe as tall as its content, so window size and getBoundingClientRect
    say nothing about what the visitor sees; an IntersectionObserver does, and scrollIntoView inside
    the iframe also scrolls the outer page (both checked on the live Space)."""
    return ("() => { const el = document.getElementById('%s'); if (!el) return [];"
            " const o = new IntersectionObserver(([e]) => { o.disconnect();"
            " const topHidden = e.intersectionRect.top > e.boundingClientRect.top + 1;"
            " const tooLittle = e.intersectionRect.height < Math.min(e.boundingClientRect.height, 250);"
            " if (!e.isIntersecting || topHidden || tooLittle) el.scrollIntoView({block: 'start'}); });"
            " o.observe(el); return []; }" % elem_id)


def run_ask(question, *inputs):
    """Streams the LangGraph run: the deterministic result appears as soon as the applicant is
    scored, then each LLM draft and guardrail decision, then the final answer."""
    if not question or not question.strip():
        yield ("<div class='warn'>Type a question in the box above, or click one of the sample questions.</div>", "")
        return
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
            quota = state.get("llm_error") == core.QUOTA_ERROR
            if state.get("llm_error") and not quota:
                trace.append(f"LLM unavailable: {state['llm_error']}")
            if state["answer"]:
                narrative = state["answer"].split("\n\n", 1)[-1][len(fact):].strip()
                source = (f"Narrative written by the local LLM ({core.LLM_NAME})" if state["llm_used"]
                          else "Fixed answer for this type of question (the LLM is not used for it)"
                          if state.get("fixed_answer")
                          else "Narrative from the deterministic fallback (LLM unavailable or its drafts failed the guardrails)")
                body = f"{fact} {narrative}\n\n<sub>{source}</sub>"
                if quota:
                    body += f"\n\n> ⚠️ {core.QUOTA_MESSAGE}"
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
    """Detailed tables behind the dashboard cards."""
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
"""


def kpi(label: str, value: str, sub: str, color: str) -> str:
    return (f"<div class='kpi' style='--accent:{color}'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>")


def kv_rows(pairs) -> str:
    return "<div class='kv-grid'>" + "".join(
        f"<div class='kv-row'><span>{k}</span><b>{v}</b></div>" for k, v in pairs) + "</div>"


def dashboard_html() -> str:
    """Page header, KPI cards and summary cards, from the aggregate JSON files only."""
    m = core.METRICS
    status = core.agent_status
    dot = "#16a34a" if status == "ready" else "#d97706" if status.startswith("starting") else "#dc2626"
    head = (f"<div class='page-head'><h1>Portfolio Overview</h1><div class='muted'>AI agent: "
            f"<b style='color:{dot}'>● {status[:1].upper() + status[1:]}</b> · {core.LLM_NAME if core.llm else 'no LLM'}"
            f"</div></div>")
    try:
        p = core.portfolio_summary()
    except Exception as e:  # PortfolioUnavailable or an unreadable file
        msg = str(e) if isinstance(e, core.PortfolioUnavailable) else f"Portfolio results could not be read ({type(e).__name__})."
        portfolio = f"<div class='card-html'><h3>Portfolio (CPLEX optimization)</h3><p class='muted'>{msg}</p></div>"
    else:
        a, rob, bt = p["assumptions"], p["robustness"], p["backtest"]
        c = p["caps"][p["published_cap"]]
        r = rob["expected_annualised_return_effective"]
        stale = ("<p class='warn'>These results were computed with a different model than the one being served.</p>"
                 if not p.get("matches_deployed_model") else "")
        cards = "".join([
            kpi("Loans selected", f"{c['loans_selected']}", f"of {a['candidates']} candidates", "#0b4fb3"),
            kpi("Capital deployed", f"{c['capital_deployed'] / 1e6:.2f}M", "dataset currency units", "#16a34a"),
            kpi("Expected annual return", f"{c['expected_annualised_return_effective']:.2%}",
                "effective, before costs", "#d97706"),
            kpi("Avg default prob", f"{c['avg_predicted_pd']:.2%}", "selected loans, predicted", "#dc2626"),
        ])
        summary = kv_rows([
            ("Loans selected", f"{c['loans_selected']}"),
            ("Per-loan cap", f"{p['published_cap']} of budget"),
            ("Capital deployed", f"{c['capital_deployed']:,.0f}"),
            ("Budget used", f"{c['budget_used_share']:.2%}"),
            ("Expected profit", f"{c['expected_profit']:,.0f}"),
            (f"Return range ({rob['samples']} samples)", f"{r['p5']:.2%} – {r['p95']:.2%}"),
            ("Backtest: predicted default", f"{bt['avg_predicted_pd']:.2%}"),
            ("Backtest: actual default", f"{bt['actual_default_rate']:.2%} (95% CI {bt['actual_default_rate_95ci'][0]:.2%}"
                                         f" – {bt['actual_default_rate_95ci'][1]:.2%})"),
        ])
        portfolio = (f"<div class='kpis'>{cards}</div><div class='card-html'><h3>Portfolio Summary</h3>{stale}{summary}"
                     f"<p class='muted small'>CPLEX selects loans to maximise expected profit; loans priced at "
                     f"{a['loan_rate_nominal_annual']:.0%} nominal. Backtest over {bt['distinct_loans']:,} distinct loans.</p></div>")
    model = kv_rows([
        ("Test AUC-ROC", f"{m['auc_roc']}"), ("Gini", f"{m['gini']}"),
        ("KS", f"{m['ks']}"), ("PR-AUC", f"{m['pr_auc']}"),
        ("Brier score", f"{m['brier']}"), ("Calibration error (ECE)", f"{m['ece']}"),
        ("Mean predicted PD", f"{m['mean_predicted_pd']:.2%}"), ("Actual default rate", f"{m['actual_default_rate']:.2%}"),
    ])
    model_card = (f"<div class='card-html'><h3>Champion Model</h3>{model}<p class='muted small'>XGBoost, "
                  f"{m['n_features']} features, {m['n_trees']} trees, hold-out n={m['test_size']:,}. "
                  f"No protected attributes (gender, age, family status) are used.</p></div>")
    return head + portfolio + model_card


def dashboard():
    return dashboard_html(), dashboard_md()


THEME = gr.themes.Soft(
    primary_hue="blue", neutral_hue="slate",
    font=["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
).set(
    body_background_fill="#f8fafc",
    button_primary_background_fill="#0b3d91", button_primary_background_fill_hover="#0b4fb3",
    button_primary_text_color="#ffffff", button_large_radius="8px", button_medium_radius="8px",
    input_radius="8px", block_radius="12px",
    block_title_background_fill="transparent", block_title_text_color="#64748b", block_title_padding="0",
    block_title_text_weight="400", block_label_background_fill="transparent", block_label_text_color="#64748b",
    block_shadow="none", block_border_width="0px",
)

CSS = """
.gradio-container {max-width: 100% !important; padding: 0 !important; margin: 0 !important; background: #f8fafc !important; overflow: visible !important;}
.gradio-container > .main, .gradio-container .wrap, .gradio-container .contain {padding: 0 !important; margin: 0 !important; max-width: 100% !important;}
body {margin: 0 !important;}
#shell {gap: 0 !important; min-height: 100vh !important; flex-wrap: nowrap !important;}
#sidebar {background: linear-gradient(180deg, #0b3d91 0%, #062c6e 100%) !important; padding: 20px 10px !important;
          min-height: 100vh !important; align-self: stretch !important; gap: 6px !important;
          border-radius: 0 !important;}
#sidebar .brand {padding: 4px 12px 20px !important; border-bottom: 1px solid #ffffff22 !important; margin-bottom: 10px !important;}
#sidebar .brand-title {color: #fff !important; font-size: 1.35em !important; font-weight: 700 !important;}
#sidebar .brand-sub {color: #93c5fd !important; font-size: .85em !important;}
#sidebar .side-foot {color: #93c5fd !important; font-size: .78em !important; padding: 16px 12px 0 !important; border-top: 1px solid #ffffff22 !important;
                     margin-top: 24px !important; line-height: 1.6 !important;}
#sidebar .html-container, #sidebar .prose {background: transparent !important; padding: 0 !important;}
.nav {background: transparent !important; color: #dbeafe !important; border: none !important; box-shadow: none !important;
      justify-content: flex-start !important; font-weight: 500 !important; padding: 10px 14px !important;}
.nav:hover {background: #ffffff18 !important;}
.nav.active {background: #1d64d8 !important; color: #fff !important;}
#main {padding: 28px 32px !important; background: #f8fafc !important;}
.page-head h1 {font-size: 1.7em !important; font-weight: 700 !important; color: #1e293b !important; margin: 0 0 4px !important;}
.page-head {margin-bottom: 18px !important;}
.muted {color: #64748b !important;} .small {font-size: .85em !important;}
.kpis {display: grid !important; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)) !important; gap: 18px !important; margin-bottom: 22px !important;}
.kpi {background: #fff !important; border-radius: 12px !important; padding: 20px 22px !important; border-left: 4px solid var(--accent) !important;
      box-shadow: 0 1px 3px #0f172a14, 0 1px 2px #0f172a0a !important;}
.kpi-label {font-size: .78em !important; letter-spacing: .08em !important; text-transform: uppercase !important; color: #64748b !important;}
.kpi-value {font-size: 2em !important; font-weight: 700 !important; color: var(--accent) !important; margin: 6px 0 2px !important;}
.kpi-sub {font-size: .82em !important; color: #64748b !important;}
.card-html, .card {background: #fff !important; border-radius: 12px !important; padding: 22px 24px !important;
                   box-shadow: 0 1px 3px #0f172a14, 0 1px 2px #0f172a0a !important; border: none !important; margin-bottom: 22px !important;}
.card-html h3, .card h3 {font-size: 1.15em !important; font-weight: 700 !important; color: #1e293b !important; margin: 0 0 12px !important;}
.kv-grid {display: grid !important; grid-template-columns: 1fr 1fr !important; column-gap: 28px !important;}
.kv-row {display: flex !important; justify-content: space-between !important; padding: 11px 0 !important; border-bottom: 1px solid #e2e8f0 !important; color: #475569 !important;}
.kv-row b {color: #0f172a !important; text-align: right !important;}
.kv {display: flex !important; justify-content: space-between !important; align-items: center !important; padding: 10px 0 !important; color: #475569 !important;}
.pill {padding: 5px 14px !important; border-radius: 999px !important; font-weight: 700 !important; font-size: .85em !important; border: 1px solid !important;}
.big {font-size: 1.9em !important; font-weight: 700 !important; color: #0f172a !important;}
.warn {color: #9a3412 !important; background: #ffedd5 !important; padding: 8px 12px !important; border-radius: 8px !important;}
.info-card {background: #eff6ff !important; border: 1px solid #bfdbfe !important; border-radius: 12px !important; padding: 16px 18px !important;}
.info-title {color: #1d4ed8 !important; font-weight: 700 !important; font-size: .8em !important; letter-spacing: .05em !important; text-transform: uppercase !important; margin-bottom: 8px !important;}
.info-grid {display: grid !important; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)) !important; gap: 6px 20px !important;
            color: #2563eb !important; font-size: .9em !important;}
.info-grid b {color: #0f172a !important; font-weight: 500 !important;}
.qpill {border-radius: 999px !important; font-size: .82em !important; font-weight: 400 !important;
        background: #fff !important; border: 1px solid #cbd5e1 !important; color: #475569 !important;}
.qpill:hover {background: #0b3d91 !important; color: #fff !important; border-color: #0b3d91 !important;}
.card table {width: 100% !important; border-collapse: collapse !important; font-size: .9em !important; display: table !important;}
.card th, .card td {border: none !important; border-bottom: 1px solid #e2e8f0 !important; padding: 8px 4px !important; background: transparent !important;}
.card div:has(> table) {border: none !important; box-shadow: none !important;}
.card th {color: #64748b !important; font-weight: 500 !important; text-align: left !important;}
footer {display: none !important;}
#decision-card .modebar-container, #decision-card .modebar {display: none !important;}
@media (max-width: 820px) {
  #shell {flex-direction: column !important; flex-wrap: wrap !important;}
  #sidebar {min-height: auto !important; position: static !important; width: 100% !important; flex-direction: row !important;
            flex-wrap: wrap !important; align-items: center !important;}
  #sidebar .brand, #sidebar .side-foot {display: none !important;}
  .nav {flex: 1 1 auto !important;}
  #main {padding: 18px 14px !important;}
  .kv-grid {grid-template-columns: 1fr !important;}
}
"""

# Always render the light design: Gradio follows the visitor's system dark mode otherwise.
JS = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); }
}"""

LAUNCH_KW = dict(theme=THEME, css=CSS, js=JS)

PAGES = ["Dashboard", "Scorer", "AI Agent"]
ICONS = {"Dashboard": "▦", "Scorer": "⌕", "AI Agent": "◎"}

with gr.Blocks(title="Credit Decisioning System", analytics_enabled=False) as demo:
    with gr.Row(elem_id="shell", equal_height=False):
        with gr.Column(elem_id="sidebar", scale=0, min_width=220):
            gr.HTML("<div class='brand'><div class='brand-title'>Credit</div>"
                    "<div class='brand-sub'>Decisioning System</div></div>")
            navs = [gr.Button(f"{ICONS[p]}  {p}", elem_classes=["nav", "active"] if i == 0 else ["nav"])
                    for i, p in enumerate(PAGES)]
            gr.HTML("<div class='side-foot'>XGBoost + LangGraph + CPLEX<br>Open-weights LLM on ZeroGPU</div>")

        with gr.Column(elem_id="main", scale=1):
            # ---------------------------------------------------------------- Dashboard
            with gr.Column(visible=True) as page_dash:
                dash = gr.HTML()
                with gr.Accordion("Detailed tables: all per-loan caps, backtest, policy bands", open=False):
                    dash_details = gr.Markdown()
                gr.Button("Refresh", size="sm").click(dashboard, outputs=[dash, dash_details],
                                                      api_name="dashboard", api_visibility="undocumented")

            # ---------------------------------------------------------------- Scorer
            with gr.Column(visible=False) as page_score:
                gr.HTML("<div class='page-head'><h1>Applicant Scorer</h1></div>")
                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes="card", scale=1):
                        gr.HTML("<h3>Applicant Features</h3><div class='muted small'>Fields marked (required) are "
                                "present in over 99.5% of training applications. "
                                + ("Optional fields left blank are passed to the model as missing values. "
                                   if core.NATIVE_MISSING else
                                   "Blank fields use typical values from the training data. ")
                                + "Ratios are computed from the amounts you enter.</div>")
                        with gr.Row():
                            ext1 = num(field_label("EXT_SOURCE_1", ", 0-1"))
                            ext2 = num(field_label("EXT_SOURCE_2", ", 0-1"))
                        with gr.Row():
                            ext3 = num(field_label("EXT_SOURCE_3", ", 0-1"))
                            income = num(field_label("AMT_INCOME_TOTAL"))
                        with gr.Row():
                            credit = num(field_label("AMT_CREDIT"))
                            annuity = num(field_label("AMT_ANNUITY"))
                        with gr.Row():
                            goods = num(field_label("AMT_GOODS_PRICE"))
                            emp = num(field_label("EMPLOYMENT_YEARS"),
                                            info="Blank if not currently employed (pensioner or unemployed).")
                        with gr.Row():
                            age = num("Age (years)",
                                            visible=used("AGE_YEARS") or used("DAYS_BIRTH"))
                            fam = num("Family members",
                                            visible=used("CNT_FAM_MEMBERS"))
                            kids = num("Children",
                                             visible=used("CNT_CHILDREN"))
                        with gr.Accordion("Applicant profile", open=False):
                            def choice(feature, label):
                                return gr.Dropdown([NOT_PROVIDED] + [c for c in CAT.get(feature, {}) if c != "MISSING"],
                                                   value=NOT_PROVIDED, label=field_label(feature) if used(feature) else label,
                                                   visible=used(feature))
                            with gr.Row():
                                contract = choice("NAME_CONTRACT_TYPE", "Contract type")
                                income_type = choice("NAME_INCOME_TYPE", "Income type")
                            with gr.Row():
                                education = choice("NAME_EDUCATION_TYPE", "Education")
                                family = choice("NAME_FAMILY_STATUS", "Family status")
                            with gr.Row():
                                housing = choice("NAME_HOUSING_TYPE", "Housing")
                                occupation = choice("OCCUPATION_TYPE", "Occupation")
                            with gr.Row():
                                own_car = gr.Radio(["Yes", "No", NOT_PROVIDED], value=NOT_PROVIDED,
                                                   label=field_label("FLAG_OWN_CAR"), visible=used("FLAG_OWN_CAR"))
                                own_realty = gr.Radio(["Yes", "No", NOT_PROVIDED], value=NOT_PROVIDED,
                                                      label=field_label("FLAG_OWN_REALTY"), visible=used("FLAG_OWN_REALTY"))
                        score_btn = gr.Button("Score Applicant", variant="primary", size="lg")
                        with gr.Row():
                            example_btn = gr.Button("Load example applicant", size="sm")
                        gr.HTML("<div class='muted small'>The example is synthetic: made-up values, not a real applicant.</div>")
                    with gr.Column(elem_classes="card", scale=1, elem_id="decision-card"):
                        gr.HTML("<h3>Decision</h3>")
                        decision_html = gr.HTML(SCORE_PLACEHOLDER)
                        gr.HTML("<h3 style='margin-top:14px;font-size:1em'>Top SHAP Factors</h3>")
                        shap_plot = gr.Plot(show_label=False)
                        details_md = gr.Markdown()

            # ---------------------------------------------------------------- AI Agent
            with gr.Column(visible=False) as page_agent:
                gr.HTML("<div class='page-head'><h1>AI Loan Officer Agent</h1><div class='muted'>The agent uses the "
                        "applicant from the Scorer page. It retrieves the relevant credit policy (FAISS), reads the "
                        "SHAP factors, and an open-weights LLM writes the narrative inside guardrails. The decision "
                        "appears at once; the narrative usually follows within a few seconds.</div>"
                        "<div class='muted small' style='margin-top:6px'>Free AI answers are limited by Hugging Face's GPU "
                        "quota; logging in to Hugging Face gives more. When the quota runs out, a fixed answer is shown "
                        "instead.</div></div>")
                applicant_html = gr.HTML(applicant_card())
                with gr.Column(elem_classes="card"):
                    gr.HTML("<h3 style='font-size:1em'>Sample Questions</h3>")
                    with gr.Row():
                        qbtns = [gr.Button(q, size="sm", elem_classes="qpill", scale=0) for q in SAMPLE_QUESTIONS]
                    question = gr.Textbox("", placeholder=SAMPLE_QUESTIONS[0], label="Your Question", lines=3, max_length=1000)
                    ask_btn = gr.Button("Ask Agent", variant="primary", size="lg")
                with gr.Column(elem_classes="card", elem_id="answer-card"):
                    gr.HTML("<h3>Agent Answer</h3>")
                    agent_decision = gr.HTML(AGENT_PLACEHOLDER)
                    agent_md = gr.Markdown()

    inputs = [ext1, ext2, ext3, income, credit, annuity, goods, age, emp, fam, kids,
              contract, income_type, education, family, housing, occupation, own_car, own_realty]
    pages = [page_dash, page_score, page_agent]

    def show(i):
        return ([gr.update(visible=j == i) for j in range(len(pages))]
                + [gr.update(elem_classes=["nav", "active"] if j == i else ["nav"]) for j in range(len(navs))])

    for i, nav in enumerate(navs):
        ev = nav.click(lambda i=i: show(i), outputs=pages + navs, show_progress="hidden", queue=False)
        if PAGES[i] == "AI Agent":
            ev.then(applicant_card, inputs, applicant_html, show_progress="hidden", queue=False)

    score_btn.click(run_score, inputs, [decision_html, details_md, shap_plot], api_name="score",
                    api_visibility="undocumented").then(None, js=scroll_js("decision-card"))
    # A changed applicant clears the old score and the agent's old answer. In the browser only (no
    # server round trip), so a late event can't wipe a newer result.
    for field in inputs:
        field.change(None, outputs=[decision_html, details_md, shap_plot, agent_decision, agent_md],
                     js=CLEAR_JS, show_progress="hidden")
    # Filled in the browser, so Score right after it never runs on a half-filled form
    example_btn.click(None, outputs=inputs, js=EXAMPLE_JS)
    for b, q in zip(qbtns, SAMPLE_QUESTIONS):
        b.click(lambda q=q: q, outputs=question, show_progress="hidden", queue=False)
    ask_btn.click(run_ask, [question] + inputs, [agent_decision, agent_md],
                  concurrency_limit=1, api_name="ask", api_visibility="undocumented").then(None, js=scroll_js("answer-card"))

    demo.load(dashboard, outputs=[dash, dash_details])

demo.queue(max_size=20)

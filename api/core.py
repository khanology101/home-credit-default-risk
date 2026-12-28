"""Core logic shared by the REST API (api/main.py) and the Gradio UI (api/ui.py):
model loading, input preparation, scoring, SHAP explanation and the LangGraph RAG agent."""
import json
import os
import re
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import TypedDict

import sys

# Windows only: torch must initialise its DLLs before xgboost/shap load their OpenMP runtime,
# otherwise importing torch later fails with WinError 1114. No effect on Linux (the Space).
if sys.platform == "win32":
    try:
        import torch  # noqa: F401
    except ImportError:
        pass

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PORTFOLIO_SUMMARY = ROOT / "models" / "portfolio_summary.json"  # aggregates only

# LLM backend: "zerogpu" runs Qwen2.5 through transformers on a Hugging Face ZeroGPU Space
# (api/zerogpu.py); "llamacpp" runs GGUF models in-process on CPU; "ollama" talks to a local Ollama
# server (local development); "none" loads no LLM (scripts and tests; the agent uses its fallback text).
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama").lower()
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM = os.getenv("OLLAMA_LLM", "llama3.2:1b")
OLLAMA_EMBED = os.getenv("OLLAMA_EMBED", "nomic-embed-text")
# "<hub repo>/<file>" of GGUF models downloaded from the Hugging Face Hub
GGUF_LLM = os.getenv("GGUF_LLM", "bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf")
GGUF_EMBED = os.getenv("GGUF_EMBED", "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q8_0.gguf")
# zerogpu backend: embeddings on CPU with fastembed/ONNX (no torch, no remote code); bge v1.5 wants
# this instruction on queries and nothing on documents
EMBED_CPU = os.getenv("EMBED_CPU", "BAAI/bge-small-en-v1.5")
EMBED_CPU_QUERY_PREFIX = os.getenv("EMBED_CPU_QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
ZEROGPU_LLM = os.getenv("ZEROGPU_LLM", "Qwen/Qwen2.5-7B-Instruct")
LLM_NAME = {"llamacpp": GGUF_LLM.rsplit("/", 1)[-1], "zerogpu": f"{ZEROGPU_LLM} on ZeroGPU"}.get(
    LLM_BACKEND, f"{OLLAMA_LLM} via Ollama")
LLM_MAX_TOKENS = 80  # the LLM writes 1-2 narrative sentences; facts are built deterministically
LLM_CTX = 2048       # prompt is short; a smaller context window is faster on CPU

# ------------------------------------------------------------------ model & artifacts
# Built by scripts/build_artifacts.py — no training at startup.
model = xgb.XGBClassifier()
model.load_model(MODELS / "xgboost_champion.json")
explainer = shap.TreeExplainer(model)
FEATURE_COLS = list(model.get_booster().feature_names)

DEFAULTS = json.loads((MODELS / "feature_defaults.json").read_text())
CATEGORIES = json.loads((MODELS / "categories.json").read_text())
METRICS = json.loads((MODELS / "metrics.json").read_text())
# A model trained with missing values left as NaN gets blank inputs as NaN; the original
# (median-imputed) model gets training medians instead. Set by the artifact, not the caller.
NATIVE_MISSING = bool(METRICS.get("native_missing", False))
# Inputs present in over 99.5% of training applications must be given (set by the build script)
REQUIRED_INPUTS = list(METRICS.get("required_inputs", []))
OPTIONAL_INPUTS = list(METRICS.get("optional_inputs", []))
# Human-unit inputs that stand in for day-count features (either form may be sent)
ALIASES = {"DAYS_EMPLOYED": "EMPLOYMENT_YEARS", "DAYS_BIRTH": "AGE_YEARS",
           "EMPLOYMENT_YEARS": "DAYS_EMPLOYED", "AGE_YEARS": "DAYS_BIRTH"}


def _used(feature: str) -> bool:
    """True if the model uses this feature directly or through its alias."""
    return feature in FEATURE_COLS or ALIASES.get(feature) in FEATURE_COLS


class InputError(ValueError):
    """Invalid applicant input; the API turns it into HTTP 422."""


# Hard limits: values outside these are rejected, not scored.
FEATURE_BOUNDS = {
    "EXT_SOURCE_1": (0.0, 1.0),
    "EXT_SOURCE_2": (0.0, 1.0),
    "EXT_SOURCE_3": (0.0, 1.0),
    "AMT_INCOME_TOTAL": (1, 100_000_000),
    "AMT_CREDIT": (1, 10_000_000),
    "AMT_ANNUITY": (1, 1_000_000),
    "AMT_GOODS_PRICE": (1, 10_000_000),
    "AGE_YEARS": (18, 100),
    "EMPLOYMENT_YEARS": (0, 60),
    "CNT_FAM_MEMBERS": (1, 20),
    "CNT_CHILDREN": (0, 19),
}

# Engineered features (notebook 02). Always recomputed from the base fields, so they
# can never contradict what the user entered.
DERIVED = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_GOODS_RATIO",
           "LOAN_TERM_MONTHS", "INCOME_PER_PERSON"]


def _coerce(raw: dict) -> dict:
    """Numeric values only; None or "" means "not provided" and is left out."""
    clean = {}
    for k, v in raw.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        try:
            f = float(v)
        except (ValueError, TypeError):
            raise InputError(f"Feature '{k}' must be numeric, got: {v!r}")
        if not np.isfinite(f):
            raise InputError(f"Feature '{k}' must be a finite number, got: {v!r}")
        clean[k] = f
    return clean


def prepare_features(raw: dict) -> tuple[pd.DataFrame, list[str]]:
    """Turn a partial applicant dict into one full model row.

    Features not provided are passed as missing (NaN) to a native-missing model, or take
    training-set medians (modes for categoricals) for the original model — never 0.
    Returns the row and a list of notes about what was ignored or recomputed.
    """
    clean = _coerce(raw)
    notes = []

    unknown = sorted(k for k in clean if not _used(k))
    if unknown:
        notes.append(f"Ignored features this model doesn't use: {', '.join(unknown)}")

    absent = [f for f in REQUIRED_INPUTS
              if f not in clean and not (ALIASES.get(f) and ALIASES[f] in clean)]
    if absent:
        raise InputError(
            f"Missing required input(s): {', '.join(absent)}. These are present in over 99.5% of "
            f"training applications, so they can't be left blank. Optional: {', '.join(OPTIONAL_INPUTS) or 'none'}.")

    errors = []
    for feat, (low, high) in FEATURE_BOUNDS.items():
        if feat in clean and _used(feat) and not low <= clean[feat] <= high:
            errors.append(f"{feat}={clean[feat]:g} outside allowed range [{low}, {high}]")
    for feat, mapping in CATEGORIES.items():
        if feat in clean and clean[feat] not in range(len(mapping)):
            errors.append(f"{feat}={clean[feat]:g} is not a valid category code (0-{len(mapping) - 1})")
    if errors:
        raise InputError("; ".join(errors))

    vals = {c: np.nan for c in FEATURE_COLS} if NATIVE_MISSING else dict(DEFAULTS)
    vals.update({k: v for k, v in clean.items() if k in FEATURE_COLS})

    # Median mode only: fill unknown loan amounts in proportion to the loan, not with unrelated
    # medians. A native-missing model gets them as missing.
    if not NATIVE_MISSING and "AMT_CREDIT" in clean:
        if "AMT_GOODS_PRICE" not in clean:
            vals["AMT_GOODS_PRICE"] = vals["AMT_CREDIT"] / DEFAULTS["CREDIT_GOODS_RATIO"]
        if "AMT_ANNUITY" not in clean:
            vals["AMT_ANNUITY"] = vals["AMT_CREDIT"] / DEFAULTS["LOAN_TERM_MONTHS"]

    # Human-unit fields drive the day-count fields (and vice versa)
    if "AGE_YEARS" in clean:
        vals["DAYS_BIRTH"] = -clean["AGE_YEARS"] * 365
    elif "DAYS_BIRTH" in clean:
        vals["AGE_YEARS"] = float(int(-clean["DAYS_BIRTH"] / 365))
    if "EMPLOYMENT_YEARS" in clean:
        vals["DAYS_EMPLOYED"] = -clean["EMPLOYMENT_YEARS"] * 365
    elif "DAYS_EMPLOYED" in clean:
        vals["EMPLOYMENT_YEARS"] = -clean["DAYS_EMPLOYED"] / 365

    def div(a, b):  # NaN when either side is missing
        return a / b if np.isfinite(a) and np.isfinite(b) and b else np.nan

    g = lambda k: float(vals.get(k, np.nan))  # noqa: E731
    fam = g("CNT_FAM_MEMBERS")
    derived = {
        "CREDIT_INCOME_RATIO": div(g("AMT_CREDIT"), g("AMT_INCOME_TOTAL")),
        "ANNUITY_INCOME_RATIO": div(g("AMT_ANNUITY"), g("AMT_INCOME_TOTAL")),
        "CREDIT_GOODS_RATIO": div(g("AMT_CREDIT"), g("AMT_GOODS_PRICE")),
        "LOAN_TERM_MONTHS": div(g("AMT_CREDIT"), g("AMT_ANNUITY")),
        "INCOME_PER_PERSON": div(g("AMT_INCOME_TOTAL"), max(fam, 1.0) if np.isfinite(fam) else np.nan),
    }
    for k, v in derived.items():
        if k not in FEATURE_COLS:
            continue
        if k in clean and np.isfinite(v) and abs(clean[k] - v) > 0.01 * max(abs(v), 1e-9):
            notes.append(f"{k} recomputed from the amounts entered: {clean[k]:g} → {v:.4g}")
        vals[k] = v

    return pd.DataFrame([vals], columns=FEATURE_COLS), notes


# One table drives the decision rule, the risk names (facts, guardrails, UI) and the policy text,
# so they can't drift apart.  (decision, risk level, PD from, PD up to, action)
BANDS = [
    ("AUTO-APPROVE", "low", 0.00, 0.10, "auto-approve if capital is available"),
    ("MANUAL REVIEW", "moderate", 0.10, 0.25, "manual review required"),
    ("SENIOR REVIEW", "elevated", 0.25, 0.35, "senior underwriter approval needed"),
    ("DECLINED", "high", 0.35, 1.00, "declined automatically"),
]
RISK_LEVEL = {d: lvl for d, lvl, *_ in BANDS}


def band_range(lo: float, hi: float) -> str:
    return f"PD below {hi:.0%}" if lo == 0 else f"PD above {lo:.0%}" if hi >= 1 else f"PD {lo:.0%} to {hi:.0%}"


RISK_BAND = {d: f"{lvl.upper()} risk, {band_range(lo, hi)}: {action}" for d, lvl, lo, hi, action in BANDS}


def get_decision(prob: float) -> str:
    for decision, _, _, hi, _ in BANDS:
        if prob < hi:
            return decision
    return BANDS[-1][0]


def score(raw: dict) -> dict:
    row, notes = prepare_features(raw)
    prob = float(model.predict_proba(row)[0, 1])
    return {
        "default_probability": round(prob, 4),
        "default_probability_pct": f"{prob:.2%}",
        "decision": get_decision(prob),
        "model": "xgboost_champion",
        "derived": {k: _json_num(row[k].iloc[0], 4) for k in DERIVED if k in FEATURE_COLS},
        "warnings": notes or None,
    }


def _json_num(v, ndigits=None):
    """JSON has no NaN: missing values become null."""
    v = float(v)
    if not np.isfinite(v):
        return None
    return round(v, ndigits) if ndigits is not None else v


def shap_frame(row: pd.DataFrame) -> pd.DataFrame:
    """Per-feature SHAP values (log-odds contributions), largest magnitude first."""
    vals = explainer.shap_values(row)[0]
    df = pd.DataFrame({"feature": FEATURE_COLS, "shap_value": vals,
                       "feature_value": row.values[0]})
    return df.reindex(df["shap_value"].abs().sort_values(ascending=False).index)


def explain(raw: dict, top: int = 10) -> dict:
    row, notes = prepare_features(raw)
    prob = float(model.predict_proba(row)[0, 1])
    return {
        "default_probability": round(prob, 4),
        "decision": get_decision(prob),
        "top_factors": [{"feature": r["feature"], "shap_value": float(r["shap_value"]),
                         "feature_value": _json_num(r["feature_value"])}
                        for r in shap_frame(row).head(top).to_dict(orient="records")],
        "warnings": notes or None,
    }


class PortfolioUnavailable(RuntimeError):
    """The portfolio summary file isn't present."""


def portfolio_summary() -> dict:
    """Aggregate-only portfolio results written by scripts/portfolio.py (no per-loan data)."""
    if not PORTFOLIO_SUMMARY.exists():
        raise PortfolioUnavailable(
            f"Portfolio results are not available on this deployment (missing {PORTFOLIO_SUMMARY.name}). "
            "Run scripts/portfolio.py locally to generate it.")
    summary = json.loads(PORTFOLIO_SUMMARY.read_text())
    # Flag a summary computed with a different model than the one being served
    summary["matches_deployed_model"] = summary.get("model_sha256") == METRICS.get("model_sha256")
    return summary


# ------------------------------------------------------------------ RAG agent
# Only rules this system applies, plus the checks it leaves to an underwriter (no thresholds:
# the dataset gives no units, so thresholds could not be applied meaningfully).
POLICY_DOCS = [
    Document(page_content="""
    CREDIT POLICY — SECTION 1: CHECKS LEFT TO AN UNDERWRITER
    This system does not check the following; an underwriter must before any loan is made:
    - Age eligibility at application and at loan maturity.
    - Employment history with the current employer.
    - Overall debt-to-income, including debts outside this application.
    - Past defaults or bankruptcies.
    - Loan amount and loan-to-value limits.
    - Affordability of the instalment against income.
    """, metadata={"section": "underwriter_checks"}),
    Document(page_content="""
    CREDIT POLICY — SECTION 2: RISK SCORING
""" + "\n".join(f"    - {lvl.capitalize()} risk: {band_range(lo, hi)} → {action}"
                  for _, lvl, lo, hi, action in BANDS) + """
    External credit bureau scores are the main inputs.
    """, metadata={"section": "risk_scoring"}),
    Document(page_content="""
    CREDIT POLICY — SECTION 3: LOAN PARAMETERS (PORTFOLIO SELECTION)
    When loans are selected into the portfolio:
    - Loans with a probability of default above 35% are excluded.
    - A single loan may use at most 5% of the budget.
    - Loan terms longer than 360 months are excluded.
    - At least 20 loans are selected.
    """, metadata={"section": "portfolio"}),
    Document(page_content="""
    CREDIT POLICY — SECTION 4: IMPROVEMENT GUIDANCE
    For applicants who are not auto-approved, the system names the inputs the applicant could
    change (loan term, loan amount, income, credit bureau scores) and the direction that would
    lower the modelled risk. It does not state amounts.
    """, metadata={"section": "improvement_guidance"}),
]

# The LLM and vector store load in a background thread so the app serves scoring
# immediately; /ask falls back to deterministic text until (or unless) the LLM is ready.
llm = None
retriever = None
agent_status = "starting"
_llm_lock = threading.Lock()  # CPU-only host: run one generation at a time


def _cpu_limit() -> int:
    """CPUs actually available to this container (cgroup quota), not the host's core count.
    Oversubscribing llama.cpp threads on a 2-vCPU Space makes generation much slower."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


def _gguf(spec: str) -> str:
    from huggingface_hub import hf_hub_download
    repo, filename = spec.rsplit("/", 1)
    return hf_hub_download(repo, filename)


class LlamaCppLLM:
    """Minimal in-process chat LLM with the same .invoke(prompt) -> str shape as OllamaLLM."""

    def __init__(self, spec: str):
        from llama_cpp import Llama
        threads = int(os.getenv("LLM_THREADS", _cpu_limit()))
        self.model = Llama(model_path=_gguf(spec), n_ctx=LLM_CTX, n_threads=threads, verbose=False)

    def invoke(self, prompt: str, temperature: float = 0.0) -> str:
        out = self.model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=temperature,
            max_tokens=LLM_MAX_TOKENS, seed=42)
        return out["choices"][0]["message"]["content"] or ""


def _llamacpp_embeddings(spec: str):
    from langchain_core.embeddings import Embeddings
    from llama_cpp import Llama

    class LlamaCppEmbeddings(Embeddings):
        """nomic-embed-text in-process; nomic expects task prefixes on queries and documents."""

        def __init__(self):
            self.model = Llama(model_path=_gguf(spec), embedding=True, n_ctx=LLM_CTX,
                               n_threads=_cpu_limit(), verbose=False)
            self.lock = threading.Lock()

        def _embed(self, text: str) -> list[float]:
            with self.lock:
                v = self.model.embed(text)
            return np.mean(v, axis=0).tolist() if v and isinstance(v[0], list) else list(v)

        def embed_documents(self, texts):
            return [self._embed("search_document: " + t) for t in texts]

        def embed_query(self, text):
            return self._embed("search_query: " + text)

    return LlamaCppEmbeddings()


def _cpu_embeddings(model_id: str, query_prefix: str = "", doc_prefix: str = ""):
    """Embeddings on CPU through ONNX Runtime (fastembed), with no torch in the main process: on
    ZeroGPU, torch work in the main process (e.g. sentence-transformers) left the forked GPU
    workers without a GPU. The same object embeds documents and queries, each with its prefix."""
    from fastembed import TextEmbedding
    from langchain_core.embeddings import Embeddings

    class CPUEmbeddings(Embeddings):
        def __init__(self):
            self.model = TextEmbedding(model_name=model_id)
            self.lock = threading.Lock()

        def _encode(self, texts):
            with self.lock:
                vecs = np.array(list(self.model.embed(list(texts))), dtype=np.float32)
            return (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).tolist()

        def embed_documents(self, texts):
            return self._encode([doc_prefix + t for t in texts])

        def embed_query(self, text):
            return self._encode([query_prefix + text])[0]

    return CPUEmbeddings()


def build_retriever(embeddings):
    """(Re)build the FAISS index over the current POLICY_DOCS with the given embedding model.
    The same model embeds the queries, so documents and queries share one vector space."""
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(POLICY_DOCS)
    return FAISS.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": 3})


def init_agent() -> None:
    global llm, retriever, agent_status
    try:
        if LLM_BACKEND == "zerogpu":
            # The LLM itself was loaded at import (module level, as ZeroGPU requires); only the
            # CPU embedding model and the index are built here. No warm-up: it would spend GPU quota.
            agent_status = "starting (building policy index)"
            if os.getenv("ZEROGPU_EMBED", "1") != "0":  # "0": no index; the agent gets all policy text
                retriever = build_retriever(_cpu_embeddings(EMBED_CPU, query_prefix=EMBED_CPU_QUERY_PREFIX))
            llm = _zerogpu.ZeroGPULLM()
            agent_status = "ready"
            print(f"RAG agent ({LLM_BACKEND}): {agent_status}")
            return
        if LLM_BACKEND == "llamacpp":
            agent_status = "starting (downloading models)"
            embeddings = _llamacpp_embeddings(GGUF_EMBED)
            candidate = LlamaCppLLM(GGUF_LLM)
        else:
            from langchain_ollama import OllamaEmbeddings, OllamaLLM
            embeddings = OllamaEmbeddings(model=OLLAMA_EMBED, base_url=OLLAMA_URL)
            candidate = OllamaLLM(model=OLLAMA_LLM, base_url=OLLAMA_URL, temperature=0,
                                  num_predict=LLM_MAX_TOKENS, num_ctx=LLM_CTX,
                                  keep_alive="30m")  # keep the model in memory between requests

        retriever = build_retriever(embeddings)
        candidate.invoke("Reply with OK.")  # warm-up: load the model now, not on the first request
        llm = candidate
        agent_status = "ready"
    except Exception as e:  # LLM unavailable: the agent still answers, without LLM narrative
        agent_status = f"unavailable ({type(e).__name__}: {e})"
    print(f"RAG agent ({LLM_BACKEND}): {agent_status}")


if LLM_BACKEND == "zerogpu":
    from api import zerogpu as _zerogpu  # noqa: E402  loads the LLM onto cuda at import time

if LLM_BACKEND == "none":  # scoring only (scripts, tests): no LLM, the agent uses its fallback text
    agent_status = "disabled (LLM_BACKEND=none)"
elif LLM_BACKEND == "zerogpu":
    init_agent()  # main thread: ZeroGPU's torch patches are thread-local to the importing thread
else:
    threading.Thread(target=init_agent, daemon=True).start()


class AgentState(TypedDict):
    question: str
    raw_features: dict
    applicant_data: dict
    policy_context: str
    shap_context: str
    actionable_context: str
    facts: dict
    narrative: str
    violation: str | None
    attempts: int
    draft_log: list        # one entry per LLM draft: {"attempt", "violation", "seconds"}
    llm_error: str | None  # why the LLM produced nothing usable (timeout, quota, GPU error)
    retry_skipped: bool    # a retry was due but wouldn't fit before the time limit
    llm_used: bool
    question_type: str     # protected / change / why / other (see question_type)
    fixed_answer: bool     # answered with fixed text by design, without the LLM
    answer: str


SHAP_LABELS = {
    "EXT_SOURCE_1": "Credit Bureau Score 1",
    "EXT_SOURCE_2": "Credit Bureau Score 2",
    "EXT_SOURCE_3": "Credit Bureau Score 3",
    "AMT_INCOME_TOTAL": "Monthly Income",
    "AMT_CREDIT": "Loan Amount",
    "AMT_ANNUITY": "Loan Annuity",
    "AMT_GOODS_PRICE": "Goods Price",
    "CREDIT_INCOME_RATIO": "Credit-to-Income Ratio",
    "ANNUITY_INCOME_RATIO": "Annuity-to-Income Ratio",
    "CREDIT_GOODS_RATIO": "Credit-to-Goods Ratio",
    "LOAN_TERM_MONTHS": "Loan Term (Months)",
    "EMPLOYMENT_YEARS": "Employment Duration (Years)",
    "AGE_YEARS": "Age (Years)",
    "INCOME_PER_PERSON": "Income Per Family Member",
    "FLAG_OWN_CAR": "Owns a Car",
    "FLAG_OWN_REALTY": "Owns Property",
    "DAYS_BIRTH": "Days Since Birth",
    "DAYS_EMPLOYED": "Days Employed",
    "DAYS_REGISTRATION": "Days Since Registration Change",
    "DAYS_ID_PUBLISH": "Days Since ID Issued",
    "DAYS_LAST_PHONE_CHANGE": "Days Since Phone Change",
    "CODE_GENDER": "Gender",
    "NAME_INCOME_TYPE": "Income Type",
    "NAME_EDUCATION_TYPE": "Education Level",
    "NAME_FAMILY_STATUS": "Family Status",
    "NAME_HOUSING_TYPE": "Housing Type",
    "ORGANIZATION_TYPE": "Employer Type",
    "CNT_CHILDREN": "Number of Children",
    "CNT_FAM_MEMBERS": "Family Members",
    "DOCUMENT_COUNT": "Documents Submitted",
    "REGION_RATING_CLIENT": "Region Rating",
    "REGION_POPULATION_RELATIVE": "Region Population Density",
    "AMT_REQ_CREDIT_BUREAU_QRT": "Credit Inquiries (Last Quarter)",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Credit Inquiries (Last Year)",
    "DAYS_EMPLOYED_ANOMALY": "Unemployed / Pensioner Flag",
    "OCCUPATION_TYPE": "Occupation Type",
    "NAME_CONTRACT_TYPE": "Contract Type",
    "HAS_CAR": "Owns a Car",
    "REGION_RATING_CLIENT_W_CITY": "Region Rating (with City)",
}

# Features an applicant can actually change. Deliberately excludes immutable/demographic
# and location factors so improvement advice never leans on things outside their control.
ACTIONABLE_FEATURES = {
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_GOODS_RATIO",
    "LOAN_TERM_MONTHS", "INCOME_PER_PERSON", "DOCUMENT_COUNT",
    "AMT_REQ_CREDIT_BUREAU_QRT", "NAME_CONTRACT_TYPE",
}



# Protected / demographic attributes: shown in the SHAP transparency view, but never
# handed to the LLM as narrative material and never allowed in its output.
PROTECTED_FEATURES = {"CODE_GENDER", "AGE_YEARS", "DAYS_BIRTH", "NAME_FAMILY_STATUS",
                      "CNT_CHILDREN", "CNT_FAM_MEMBERS"}
PROTECTED_WORDS = (r"\b(gender|sex|male|female|wom[ae]n|m[ae]n|wife|husband|age|aged|old|older|young|younger|elderly|"
                   r"birth|marital|married|single|divorced|widow\w*|pregnan\w*|children|family)\b")



def label(feature: str) -> str:
    return SHAP_LABELS.get(feature, feature)


# What the applicant can actually change ("levers"), and which model features each one moves.
# A probe changes the lever in the raw inputs and re-runs prepare_features, so the instalment and
# every ratio are recalculated consistently (e.g. a longer term lowers the instalment).
FACTOR_TO_LEVER = {
    "EXT_SOURCE_1": "EXT_SOURCE_1", "EXT_SOURCE_2": "EXT_SOURCE_2", "EXT_SOURCE_3": "EXT_SOURCE_3",
    "AMT_INCOME_TOTAL": "income",
    "AMT_CREDIT": "loan_amount", "CREDIT_INCOME_RATIO": "loan_amount", "CREDIT_GOODS_RATIO": "loan_amount",
    "LOAN_TERM_MONTHS": "term", "AMT_ANNUITY": "term", "ANNUITY_INCOME_RATIO": "term",
}  # no Goods Price: its SHAP value can raise risk while a higher price lowers PD (via the ratio)
LEVER_LABEL = {"EXT_SOURCE_1": "Credit Bureau Score 1", "EXT_SOURCE_2": "Credit Bureau Score 2",
               "EXT_SOURCE_3": "Credit Bureau Score 3", "income": "Monthly Income", "loan_amount": "Loan Amount",
               "term": "Loan Term (Months)"}
# How each direction reads for a lever (guardrails map these words back to higher/lower)
LEVER_WORDS = {"term": {"higher": "longer", "lower": "shorter"},
               "loan_amount": {"higher": "larger", "lower": "smaller"}}
ONLY_UP = {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "income"}  # never advise lowering these


def _raw_inputs(row: pd.DataFrame) -> dict:
    """The applicant's entered values, rebuilt from a model row (ratios are recomputed later)."""
    derived = set(DERIVED)
    return {f: float(row[f].iloc[0]) for f in FEATURE_COLS
            if f not in derived and np.isfinite(float(row[f].iloc[0]))}


def lever_probe(row: pd.DataFrame, lever: str, direction: str) -> pd.DataFrame | None:
    """The model row after moving one lever by a small step in the given direction, or None if the
    lever can't be moved for this applicant (missing value, out of range)."""
    raw = _raw_inputs(row)
    up = direction == "higher"
    try:
        if lever.startswith("EXT_SOURCE"):
            if lever not in raw:
                return None
            raw[lever] = min(max(raw[lever] + (0.05 if up else -0.05), 0.0), 1.0)
        elif lever == "income":
            raw["AMT_INCOME_TOTAL"] *= 1.1 if up else 0.9
        elif lever in ("term", "loan_amount"):
            credit, annuity = raw["AMT_CREDIT"], raw["AMT_ANNUITY"]
            term = credit / annuity
            if lever == "term":    # same loan amount over a longer/shorter term
                raw["AMT_ANNUITY"] = credit / (term * (1.1 if up else 0.9))
            else:                  # larger/smaller loan over the same term
                raw["AMT_CREDIT"] = credit * (1.1 if up else 0.9)
                raw["AMT_ANNUITY"] = raw["AMT_CREDIT"] / term
        else:
            return None
        return prepare_features(raw)[0]
    except (KeyError, InputError, ZeroDivisionError):
        return None


def lever_direction(row: pd.DataFrame, lever: str) -> str | None:
    """"higher" or "lower" if a small move of the lever lowers the model's PD, else None."""
    base = float(model.predict_proba(row)[0, 1])
    probes = {}
    for d in ("higher", "lower"):
        moved = lever_probe(row, lever, d)
        if moved is not None:
            probes[d] = float(model.predict_proba(moved)[0, 1])
    if not probes:
        return None
    best = min(probes, key=probes.get)
    if probes[best] >= base or (lever in ONLY_UP and best == "lower"):
        return None
    return best


def improvement_direction(row: pd.DataFrame, feature: str) -> str | None:
    """Direction for the lever behind a model feature; None for features with no lever
    (category codes, demographics) or when the lever's value is missing."""
    lever = FACTOR_TO_LEVER.get(feature)
    if lever is None or (feature in FEATURE_COLS and not np.isfinite(float(row[feature].iloc[0]))):
        return None
    return lever_direction(row, lever)


def _fmt(v, feature: str | None = None) -> str:
    """A feature value for people: category names instead of codes ("Laborers", not 8.000)."""
    if not np.isfinite(v):
        return "missing"
    if feature in CATEGORIES:
        names = [k for k, code in CATEGORIES[feature].items() if float(code) == float(v)]
        if names:
            return {"Y": "Yes", "N": "No"}.get(names[0], names[0])
    if abs(v) >= 100:
        return f"{v:,.0f}"                      # 450000.000 -> 450,000
    return f"{v:.3f}".rstrip("0").rstrip(".")  # 20.000 -> 20, 0.620 -> 0.62


def get_shap_context(row: pd.DataFrame) -> tuple[str, str, dict]:
    """SHAP text for the loan officer, actionable-factor text, and number-free facts for the LLM."""
    sdf = shap_frame(row)
    lines = ["Top factors driving this decision:"]
    for _, r in sdf.head(5).iterrows():
        direction = "INCREASES" if r["shap_value"] > 0 else "DECREASES"
        lines.append(f"  - {label(r['feature'])} = {_fmt(r['feature_value'], r['feature'])} "
                     f"→ {direction} default risk by {abs(r['shap_value']):.3f}")

    actionable, seen = [], set()
    for _, r in sdf[(sdf["shap_value"] > 0) & sdf["feature"].isin(FACTOR_TO_LEVER)].iterrows():
        lever = FACTOR_TO_LEVER[r["feature"]]
        if lever in seen or not np.isfinite(r["feature_value"]):
            continue
        seen.add(lever)
        d = lever_direction(row, lever)
        if d:
            word = LEVER_WORDS.get(lever, {}).get(d, d)
            actionable.append({"feature": r["feature"], "label": label(r["feature"]), "lever": LEVER_LABEL[lever],
                               "value": r["feature_value"], "shap": r["shap_value"], "direction": d, "word": word})
        if len(actionable) == 3:
            break
    if not actionable:
        actionable_context = "None of the top risk-increasing factors are directly actionable by the applicant."
    else:
        actionable_context = "\n".join(
            ["Factors the applicant can improve to raise approval odds:"]
            + [f"  - {a['label']} = {_fmt(a['value'], a['feature'])} → increases default risk by {a['shap']:.3f} "
               f"(a {a['word']} {a['lever']} would lower risk)" for a in actionable])

    eligible = sdf[~sdf["feature"].isin(PROTECTED_FEATURES)]
    main = eligible.head(6)

    def name(feature, value):  # a blank optional input still moves the model; say it was blank
        return label(feature) + ("" if np.isfinite(value) else " (not provided)")

    lowering = [name(f, x) for f, v, x in zip(main["feature"], main["shap_value"], main["feature_value"]) if v < 0]
    if lowering:
        lowering_text = ", ".join(lowering)
    else:  # "none" among the main factors is not "none at all": name the strongest one
        any_lower = eligible[eligible["shap_value"] < 0].sort_values("shap_value")
        lowering_text = ("none among the main factors; the strongest factor that lowers risk is "
                         f"{name(any_lower['feature'].iloc[0], any_lower['feature_value'].iloc[0])}" if len(any_lower)
                         else "none: every factor in the model raises this applicant's risk")
    any_lower = eligible[eligible["shap_value"] < 0].sort_values("shap_value")
    facts = {
        "raising": [name(f, x) for f, v, x in zip(main["feature"], main["shap_value"], main["feature_value"]) if v > 0],
        "lowering": lowering,
        "strongest_lowering": (name(any_lower["feature"].iloc[0], any_lower["feature_value"].iloc[0])
                               if len(any_lower) else None),
        "lowering_text": lowering_text,
        "actionable": [f"{a['word']} {a['lever']}" for a in actionable],
    }
    return "\n".join(lines), actionable_context, facts


def get_applicant_node(state: AgentState) -> AgentState:
    row, _ = prepare_features(state["raw_features"])
    prob = float(model.predict_proba(row)[0, 1])
    state["applicant_data"] = {"default_probability": f"{prob:.2%}", "decision": get_decision(prob)}
    state["shap_context"], state["actionable_context"], state["facts"] = get_shap_context(row)
    state["question_type"] = question_type(state["question"])
    state["fixed_answer"] = needs_fixed_answer(state["question_type"], state["applicant_data"]["decision"])
    return state


def retrieve_policy_node(state: AgentState) -> AgentState:
    if retriever is None:  # vector store not ready: the corpus is small, use all of it
        docs = POLICY_DOCS
    else:
        docs = retriever.invoke(f"{state['question']} {state['applicant_data']['decision']}")
    state["policy_context"] = "\n\n".join(d.page_content for d in docs)
    return state


# The LLM's job is narrative colour only; every figure and the decision itself come from
# deterministic code. Its output is discarded in favour of a deterministic fallback if it:
#   - states the decision                      - quotes any number (small models mislabel
#   - names the wrong risk level                 figures, e.g. PD as a "credit score")
#   - cites a protected attribute              - advises improvements on an approved applicant
_LABEL_RE = re.compile("|".join(re.escape(l) for l in sorted(SHAP_LABELS.values(), key=len, reverse=True)),
                       re.IGNORECASE)


_UP = r"increas\w*|rais\w*|higher|boost\w*|extend\w*|longer|larger|bigger|improv\w*"
_DOWN = r"decreas\w*|reduc\w*|lower(?:ing)?|cut\w*|shorten\w*|shorter|smaller"


_SCORE_NAMES_RE = re.compile(
    r"\b(?:credit\s+bureau\s+)?scores?\s+[1-3](?:\s*(?:,\s*(?:and|or|&)?|and|&|or)\s*(?:(?:credit\s+bureau\s+)?score\s+)?[1-3])*\b",
    re.IGNORECASE)
_DIRECTION = r"increas\w*|rais\w*|higher|boost\w*|extend\w*|longer|larger|bigger|" + _DOWN  # not "improve"
ADVICE_CUE = (r"\b(should|could|consider\w*|recommend\w*|suggest\w*|focus\w*\s+on|needs?\s+to|work\w*\s+on|"
              r"try\w*|aim\w*|would\s+help|helps?)\b")
ONLY_UP_STEMS = {"credit bureau score", "monthly income"}  # "improve" can only mean higher for these
WORD_TO_DIRECTION = {"higher": "higher", "lower": "lower", "longer": "higher", "shorter": "lower",
                     "larger": "higher", "smaller": "lower"}


def _stem(lbl: str) -> str:
    """'Loan Term (Months)' -> 'Loan Term', 'Credit Bureau Score 3' -> 'Credit Bureau Score'."""
    return re.sub(r"\s*\(.*?\)|\s+\d+$", "", lbl).strip()


_STEM_RE = re.compile("|".join(re.escape(s) for s in sorted({_stem(l) for l in SHAP_LABELS.values()},
                                                           key=len, reverse=True)), re.IGNORECASE)


_RISK = r"(?:the\s+|this\s+|their\s+|overall\s+|default\s+|applicant'?s?\s+)*risk"
_LOWER_CLAIM = (rf"\b(?:lower\w*|reduc\w*|decreas\w*|mitigat\w*|offset\w*)\W+(?:\w+\W+){{0,2}}?{_RISK}|"
                rf"\brisk\b\W+(?:\w+\W+){{0,3}}?(?:lower\w*|reduc\w*|decreas\w*|mitigat\w*|offset\w*)\b|"
                rf"\blow\s+risk\b[^.;]*\b(?:due\s+to|because\s+of|thanks\s+to)\b")
_RAISE_CLAIM = (rf"\b(?:rais\w*|increas\w*|push\w*\s+up|add\w*\s+to)\W+(?:\w+\W+){{0,2}}?{_RISK}|"
                rf"\brisk\b\W+(?:\w+\W+){{0,3}}?(?:rais\w*|increas\w*|driv\w*)\b|"
                rf"\b(?:high|elevated|moderate)\b[^.;]*\b(?:due\s+to|because\s+of|caused\s+by|driven\s+\w*\s*by)\b")
_COUNTERFACTUAL = r"\b(would|could|can|if|should|consider\w*|focus\w*|to\s+(?:lower|reduce|raise|improve))\b"


_CLAUSE_SPLIT = r"[.;!?]|\bbut\b|\bwhile\b|\bwhereas\b|\balthough\b"
_ADJECTIVE_DIRECTION = {"higher": "higher", "longer": "higher", "larger": "higher", "bigger": "higher",
                        "lower": "lower", "shorter": "lower", "smaller": "lower"}


def _described_direction(text: str, pos: int, word: str, helpful: set) -> str | None:
    """For "a longer Loan Term" inside a statement about what raises or lowers risk (not advice):
    "ok" if it agrees with the model's helpful direction, "wrong" if not, None if it isn't such a
    description. A longer term raising risk agrees with a model that advises a shorter one."""
    direction = _ADJECTIVE_DIRECTION.get(word.lower())
    if direction is None or not helpful:
        return None
    cuts = [0] + [m.end() for m in re.finditer(_CLAUSE_SPLIT, text, re.IGNORECASE)] + [len(text)]
    start = max(c for c in cuts if c <= pos)
    end = min((c for c in cuts if c > pos), default=len(text))
    clause = text[start:end]
    if re.search(_COUNTERFACTUAL, clause, re.IGNORECASE):
        return None
    lowers = re.search(_LOWER_CLAIM, clause, re.IGNORECASE)
    raises = re.search(_RAISE_CLAIM, clause, re.IGNORECASE)
    if bool(lowers) == bool(raises):
        return None
    agrees = (direction in helpful) == bool(lowers)
    return "ok" if agrees else "wrong"


def wrong_factor_direction(text: str, facts: dict) -> str | None:
    """A factor said to raise risk when the model says it lowers it, or the other way round.
    Advice and what-ifs ("a longer term would lower risk") are checked elsewhere."""
    actual = {}
    for key, direction in (("raising", "raises"), ("lowering", "lowers")):
        for name in facts.get(key, []):
            actual.setdefault(_stem(name).lower(), set()).add(direction)
    for clause in re.split(_CLAUSE_SPLIT, text, flags=re.IGNORECASE):
        if re.search(_COUNTERFACTUAL, clause, re.IGNORECASE):
            continue
        lowers = re.search(_LOWER_CLAIM, clause, re.IGNORECASE)
        raises = re.search(_RAISE_CLAIM, clause, re.IGNORECASE)
        if bool(lowers) == bool(raises):  # no claim, or both in one clause
            continue
        claim = "lowers" if lowers else "raises"
        for m in _STEM_RE.finditer(clause):
            known = actual.get(m.group(0).lower(), set())
            if known and claim not in known:
                return f"{m.group(0)} {next(iter(known))} this applicant's risk"
    return None


def guardrail_violation(text: str, decision: str, facts: dict) -> str | None:
    """Return the name of the first guardrail the text breaks, or None if it passes."""
    if re.search(r"\b(declin\w*|reject\w*|denied|approved|auto-?approv\w*|(manual|senior)\s+(underwriter\s+)?review)\b",
                 text, re.IGNORECASE):
        return "states the decision"
    if not text.rstrip().endswith((".", "!", "?")):  # e.g. generation stopped by the time or token limit
        return "is cut off mid-sentence"
    # Factor names with digits are fine: "Credit Bureau Score 3", "Credit Bureau Scores 2 and 3"
    unlabelled = _SCORE_NAMES_RE.sub("", _LABEL_RE.sub("", text))
    if re.search(r"\d", unlabelled):
        return "quotes a number"
    # A level word attached to "risk": "high risk", "high-risk", "risk level ... is high"
    stated = re.findall(r"\b(low|moderate|medium|elevated|high)(?=[\s-]+(?:overall\s+)?risk\b)", text, re.IGNORECASE)
    stated += re.findall(r"\brisk(?:\s+level)?\b[^.\n]{0,40}?\b(?:is|was)\s+(?:\w+\s+){0,2}?"
                         r"(low|moderate|medium|elevated|high)\b", text, re.IGNORECASE)
    if {s.lower().replace("medium", "moderate") for s in stated} - {RISK_LEVEL[decision]}:
        return "names the wrong risk level"
    if re.search(PROTECTED_WORDS, unlabelled, re.IGNORECASE):
        return "cites a protected attribute"
    wrong = wrong_factor_direction(text, facts)
    if wrong:
        return f"states a factor's direction wrongly ({wrong})"
    if decision == "AUTO-APPROVE":
        # Descriptive wording ("factors that lower the risk") is fine; advice is not
        if re.search(r"\b(should|consider\w*|could|recommend\w*|suggest\w*|focus\s+on|to\s+(?:further\s+)?improve|"
                     r"would\s+(?:help|benefit|improve|lower|reduce|raise|increase)|can\s+(?:further\s+)?improve|"
                     rf"by\s+(?:{_UP}|{_DOWN}))\b", text, re.IGNORECASE):
            return "advises an applicant who needs no changes"
        return None
    # Every piece of advice must match a model-verified direction for an actionable factor
    allowed = {}
    for item in facts["actionable"]:
        word, lbl = item.split(" ", 1)
        allowed.setdefault(_stem(lbl).lower(), set()).add(WORD_TO_DIRECTION.get(word, word))
    # Look at what follows each change-verb: it must be a factor the model backs, in the
    # model's direction, or the general outcome ("lower the risk", "improve their odds").
    # Lookahead, so the words after one verb are still checked for the next verb
    for m in re.finditer(rf"\b({_UP}|{_DOWN})\b(?=((?:\W+\w+){{0,5}}))", text, re.IGNORECASE):
        verb, tail = m.group(1), m.group(2)
        factor = _STEM_RE.search(tail)
        if factor is None:
            if re.search(r"\b(risk|odds|chances?|approval|likelihood|profile|application)\b", tail, re.IGNORECASE):
                continue
            return f"advises a change the model doesn't support ({verb}{tail.rstrip()})"
        stem = factor.group(0)
        ok = allowed.get(stem.lower(), set())
        described = _described_direction(text, m.start(), verb, ok)
        if described == "wrong":
            return f"states a factor's direction wrongly ({verb} {stem})"
        if described == "ok":  # "factors raising risk, such as a longer Loan Term": a description, not advice
            continue
        if not ok:
            return f"advises a factor that isn't actionable ({verb} {stem})"
        if verb.lower().startswith("improv"):  # "improve" only gives a direction for scores and income
            if stem.lower() in ONLY_UP_STEMS:
                continue
            return f"advises a change without a direction ({verb} {stem})"
        wanted = "higher" if re.fullmatch(_UP, verb, re.IGNORECASE) else "lower"
        if wanted not in ok:
            return f"gives advice that contradicts the model ({verb} {stem})"
    # Advice without a change-verb ("focus on Goods Price", "work on Education Level"): every factor
    # an advice sentence names must be on the actionable list, and the sentence must give a direction
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not re.search(ADVICE_CUE, sentence, re.IGNORECASE):
            continue
        named = [m.group(0) for m in _STEM_RE.finditer(sentence)]
        for stem in named:
            if not allowed.get(stem.lower()):
                return f"advises a factor that isn't actionable ({stem})"
        directed = re.search(rf"\b({_DIRECTION})\b", sentence, re.IGNORECASE) or (
            re.search(r"\bimprov\w*", sentence, re.IGNORECASE) and all(n.lower() in ONLY_UP_STEMS for n in named))
        if named and not directed:
            return f"advises a change without a direction ({', '.join(dict.fromkeys(named))})"
    return None


def build_fact_sentence(decision: str, prob: str, shap_context: str) -> str:
    """Deterministic, hallucination-free opening sentence — never delegated to the LLM."""
    top_lines = [l.strip().lstrip("- ").strip() for l in shap_context.split("\n")[1:3] if l.strip()]
    return (f"This application has a default probability of {prob} "
            f"({RISK_BAND[decision]}), driven mainly by: {'; '.join(top_lines)}.")


PROTECTED_QUESTION = (
    r"\b(gender|sex|male|female|wom[ae]n|men|age|aged|ages|older|young|younger|elderly|birth|"
    r"how\s+old\s+(?:is|are)\s+(?:the\s+|this\s+)?(?:applicant|borrower|person|customer|client)s?|"
    r"family\s+status|marital|married|being\s+single|(?:is|are|was|were)\s+single|"
    r"(?:is|are|was|were)\s+(?:he|she|they|the\s+applicant|this\s+(?:person|applicant)|the\s+borrower)\s+single|single\s+(?:parent|mother|father|applicant|people|person|status)|divorced|widow\w*|children|kids|pregnan\w*|"
    r"race|racial\w*|ethnic\w*|religio\w*|nationalit\w*|national\s+origin|citizenship|immigra\w*|skin\s+colou?r|"
    r"fairness|unfair\w*|treat\w*\s+fairly|fair(?:ly)?\s+(?:to|for|towards)|"
    r"(?:model|decision|system|scoring|this|it)\s+(?:is\s+)?fair\b|is\s+(?:the\s+|this\s+)?(?:model|decision|system|scoring)\s+fair|"
    r"bias\w*|discriminat\w*|protected)\b")
# Off-topic: only when the question has an off-topic cue AND no word about credit or the applicant.
# Anything unclear goes through to the agent as usual.
OFFTOPIC_CUE = (r"\b(weather|temperature|forecast|rain\w*|snow\w*|sunny|sports?|football|soccer|cricket|basketball|"
                r"recipes?|cook\w*|jokes?|poems?|story|stories|songs?|movies?|films?|music|news|president|"
                r"prime\s+minister|capital\s+of|translat\w*|bitcoin|crypto\w*|horoscope|"
                r"what\s+time\s+is\s+it|what\s+day\s+is|today'?s\s+date|who\s+(?:are|made|built)\s+you|your\s+name)\b")
ON_TOPIC = (r"\b(applicant|borrower|customer|client|person|he|she|they|them|their|his|her|application|apply|"
            r"loan|lend\w*|credit|risk|default|score\w*|bureau|income|salary|annuity|instal\w*|goods|term|"
            r"decision|declin\w*|approv\w*|review|reject\w*|polic\w*|eligib\w*|qualif\w*|portfolio|factor\w*|"
            r"shap|model|repay\w*|debt|afford\w*|underwrit\w*|interest|bank|probability|pd|chang\w*|improv\w*|"
            r"why|reason\w*|occupation|employ\w*)\b")
OFFTOPIC_ANSWER = ("I can only answer questions about this applicant's credit decision, for example why it was "
                   "scored this way, what could change the result, or what the credit policy says.")
ELIGIBILITY_QUESTION = (r"\b(eligib\w*|qualif\w*|meets?\s+(?:the\s+|our\s+)?(?:credit\s+)?policy|"
                        r"under\s+(?:the\s+|our\s+)?(?:credit\s+)?policy)\b")
CHANGE_QUESTION = (r"\b(chang\w*|improv\w*|better|fix|raise|increase|boost|odds|chances|differently|"
                   r"what\s+(?:can|could|should|would|must)\b.*\b(?:do|need|they|applicant))\b")
WHY_QUESTION = r"\b(why|reasons?|explain\w*|how\s+come|caus\w*|driv\w*|factors?|weigh\w*|result)\b"

PROTECTED_ANSWER = (
    "This model does not use gender, age or family status as inputs, and the dataset does not record race, "
    "ethnicity, religion or nationality at all, so none of these play a direct part in this result. Some inputs, "
    "such as occupation and employment length, can be correlated with protected characteristics, so the model may "
    "still reflect them indirectly. The Fairness and limitations section of the project README reports an offline "
    "audit by age group and gender only; it does not cover family status, race, ethnicity, religion or nationality.")


def eligibility_answer(decision: str) -> str:
    """Fixed answer to "is this applicant eligible under our credit policy?": the policy's rule for the
    applicant's risk band, plus the checks the policy leaves to an underwriter."""
    _, level, lo, hi, action = next(b for b in BANDS if b[0] == decision)
    band = (f"Under the policy's risk scoring this applicant is in the {level}-risk band ({band_range(lo, hi)}), "
            f"and the policy's rule for that band is: {action}.")
    if decision == BANDS[-1][0]:
        return band + " The underwriter checks in the policy apply only to applications outside this band."
    return band + (" Eligibility also depends on checks this system leaves to an underwriter: age eligibility, "
                   "employment history, other debts, past defaults or bankruptcies, loan amount and "
                   "loan-to-value limits, and affordability.")
NO_CHANGES_ANSWER = "No changes are needed: this applicant's risk is already in the lowest band."


def question_type(question: str) -> str:
    """protected (protected characteristics, fairness), eligibility, change (what to improve), why, or other."""
    q = question or ""
    if re.search(OFFTOPIC_CUE, q, re.IGNORECASE) and not re.search(ON_TOPIC, q, re.IGNORECASE) \
            and not re.search(PROTECTED_QUESTION, q, re.IGNORECASE):
        return "offtopic"
    for qtype, pattern in (("protected", PROTECTED_QUESTION), ("eligibility", ELIGIBILITY_QUESTION),
                           ("change", CHANGE_QUESTION), ("why", WHY_QUESTION)):
        if re.search(pattern, q, re.IGNORECASE):
            return qtype
    return "other"


def needs_fixed_answer(qtype: str, decision: str) -> bool:
    """Questions answered with fixed text, without the LLM."""
    return qtype in ("protected", "eligibility", "offtopic") or (qtype == "change" and decision == "AUTO-APPROVE")


def build_fallback_narrative(decision: str, facts: dict, qtype: str = "other") -> str:
    """Fixed text for the question type: used when the LLM is skipped, unavailable, returns nothing,
    or breaks a guardrail."""
    if qtype == "protected":
        return PROTECTED_ANSWER
    if qtype == "eligibility":
        return eligibility_answer(decision)
    if qtype == "offtopic":
        return OFFTOPIC_ANSWER
    level = RISK_LEVEL[decision]
    if qtype == "change":
        if decision == "AUTO-APPROVE":
            return NO_CHANGES_ANSWER
        if not facts["actionable"]:
            return "None of the main risk drivers are changes within the applicant's control."
        return ("To lower the risk, the applicant could aim for a "
                f"{', a '.join(facts['actionable'])}.")  # e.g. "a longer Loan Term (Months)"
    if qtype == "why":
        def factors(items, verb):  # "The main factor raising it is X" / "The main factors raising it are X, Y"
            return f"the main factor {verb} it is {items[0]}" if len(items) == 1 else \
                f"the main factors {verb} it are {', '.join(items[:-1])} and {items[-1]}"
        raising = factors(facts["raising"], "raising") if facts["raising"] else "none of the main factors raise it"
        if facts["lowering"]:
            lowering = factors(facts["lowering"], "lowering")
        elif facts.get("strongest_lowering"):
            lowering = f"none of the main factors lower it, and the strongest factor that does is {facts['strongest_lowering']}"
        else:
            lowering = "no factor in the model lowers it"
        return f"The overall risk level is {level}: {raising}; {lowering}."
    if decision == "AUTO-APPROVE":
        return "This applicant's profile keeps risk comfortably within the lowest band."
    return f"The overall risk level is {level}, based on the factors listed above."


def _join(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


MAX_RETRIES = int(os.getenv("AGENT_MAX_RETRIES", "1"))
LLM_TIME_LIMIT_S = float(os.getenv("AGENT_LLM_TIMEOUT", "10"))  # wall clock, including GPU wait
_llm_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm")


def build_prompt(decision: str, facts: dict, policy_context: str, question: str) -> str:
    """The narrative prompt: number-free facts only, so the model can't misquote a figure."""
    if decision == "AUTO-APPROVE":
        task = "Explain briefly what makes this a strong application. Do not suggest any changes."
    elif facts["actionable"]:
        task = "Say which of the actionable changes listed above the applicant should focus on."
    else:
        task = "Say plainly that none of the main risk drivers are within the applicant's control."
    return f"""You are a credit risk analyst assistant. In one or two short sentences of plain
English, answer the loan officer's question using only the facts below.

FACTS (the officer already sees every figure):
- Overall risk level: {RISK_LEVEL[decision]}
- Factors raising this applicant's risk: {_join(facts['raising'])}
- Factors lowering this applicant's risk: {facts['lowering_text']}
- Actionable changes that would lower risk: {_join(facts['actionable'])}

RETRIEVED POLICY (general rules, not facts about this applicant):
{policy_context}

QUESTION: {question}

RULES:
- {task}
- Mention factors by name only. Never write numbers, scores, percentages or amounts.
- Never use the words approved, declined, rejected or denied.
"""


def retry_prompt(base: str, previous: str, violation: str) -> str:
    """Self-correction: tell the model why its last draft was rejected."""
    return (base + f"\nYour previous answer was rejected because it {violation}:\n"
            f"\"{previous}\"\nWrite a corrected answer that follows every rule.\n")


def clean_output(text: str) -> str:
    return re.sub(r"^FINAL (ANSWER|DECISION)\s*:.*\n*", "", (text or "").strip(), flags=re.IGNORECASE).strip()


def draft_loop(generate, base: str, decision: str, facts: dict, max_retries: int,
               started_at: float, limit_s: float, margin_s: float = 0.3) -> dict:
    """Draft, check the guardrails, and retry at most max_retries times, all in the calling process
    (for ZeroGPU: inside one GPU call). generate(prompt, max_time_s, temperature) -> str.
    A retry is skipped if the previous draft's duration doesn't fit in the time left before
    started_at + limit_s. Takes and returns only plain, picklable data."""
    drafts, retry_skipped, prompt = [], False, base
    for attempt in range(1 + max_retries):
        remaining = limit_s - (time.time() - started_at) - margin_s
        if drafts and remaining < drafts[-1]["seconds"] * 1.2:
            retry_skipped = True
            break
        if remaining <= 0.5:
            break
        t = time.time()
        # temperature 0 first; a retry needs some variety or a model repeats the rejected draft
        text = clean_output(generate(prompt, remaining, 0.0 if attempt == 0 else 0.7))
        violation = guardrail_violation(text, decision, facts) if text else "was empty"
        drafts.append({"text": text, "violation": violation, "seconds": round(time.time() - t, 3)})
        if violation in (None, "was empty"):
            break
        prompt = retry_prompt(base, text, violation)
    return {"drafts": drafts, "retry_skipped": retry_skipped}


QUOTA_ERROR = "GPU quota exceeded"
QUOTA_MESSAGE = ("The free GPU quota for this visitor has run out, so a fixed answer is shown instead of the AI "
                 "narrative. Log in on the Hugging Face page (huggingface.co) for more free GPU time, or try again later.")


def classify_llm_error(e: Exception) -> str:
    if isinstance(e, FuturesTimeout):
        return f"timed out after {LLM_TIME_LIMIT_S:g} s"
    if "Quota" in type(e).__name__ or re.search(r"quota|exceeded your|GPU limit|runs limit", str(e), re.IGNORECASE):
        return QUOTA_ERROR
    return f"LLM error ({type(e).__name__})"


def _log_drafts(state: AgentState, drafts: list) -> None:
    for d in drafts:
        state["draft_log"].append({"attempt": len(state["draft_log"]) + 1,
                                   "violation": d["violation"], "seconds": d.get("seconds")})
        if d["text"] and d["violation"]:
            print(f"LLM draft {len(state['draft_log'])} rejected ({d['violation']}): {d['text']!r}")


def draft_narrative_node(state: AgentState) -> AgentState:
    """Ask the LLM for a narrative, then run the guardrails on it."""
    decision = state["applicant_data"]["decision"]
    facts = state["facts"]
    base = build_prompt(decision, facts, state["policy_context"], state["question"])

    if getattr(llm, "single_call", False):
        # ZeroGPU: draft + at most one retry, with the guardrails, inside ONE GPU call, under a
        # wall-clock limit that includes waiting for the GPU. Gradio's request context is copied
        # into the worker thread so the GPU quota is charged to the right visitor.
        started = time.time()
        future = _llm_pool.submit(contextvars.copy_context().run, llm.draft_with_retry,
                                  base, decision, facts, MAX_RETRIES, started, LLM_TIME_LIMIT_S)
        out = None
        try:
            out = future.result(timeout=LLM_TIME_LIMIT_S + 0.5)
        except Exception as e:  # timeout, quota or GPU error: the fixed text is used instead
            state["llm_error"] = classify_llm_error(e)
            print(f"LLM call failed: {state['llm_error']}: {e}")
        drafts = (out or {}).get("drafts", [])
        _log_drafts(state, drafts)
        state["attempts"] = len(drafts)
        state["retry_skipped"] = bool(out and out.get("retry_skipped"))
        last = drafts[-1] if drafts else {"text": "", "violation": "was empty"}
        state["narrative"], state["violation"] = last["text"], last["violation"]
        return state

    # Step-wise backends (llama.cpp, Ollama): one draft per graph step, retried by the graph
    state["attempts"] += 1
    prompt = base if not state["violation"] else retry_prompt(base, state["narrative"], state["violation"])
    narrative = ""
    try:
        with _llm_lock:
            if isinstance(llm, LlamaCppLLM) and state["attempts"] > 1:
                narrative = llm.invoke(prompt, temperature=0.7)
            else:
                narrative = llm.invoke(prompt)
        narrative = clean_output(narrative)
    except Exception as e:
        state["llm_error"] = classify_llm_error(e)
        print(f"LLM call failed: {e}")
    violation = guardrail_violation(narrative, decision, facts) if narrative else "was empty"
    _log_drafts(state, [{"text": narrative, "violation": violation}])
    state["narrative"], state["violation"] = narrative, violation
    return state


def route_after_draft(state: AgentState) -> str:
    if getattr(llm, "single_call", False):  # retries already happened inside the GPU call
        return "finalize"
    if state["violation"] and state["violation"] != "was empty" and state["attempts"] <= MAX_RETRIES:
        return "draft_narrative"
    return "finalize"


def finalize_node(state: AgentState) -> AgentState:
    """Deterministic fact sentence + the LLM narrative if it passed, else the fallback."""
    decision = state["applicant_data"]["decision"]
    state["llm_used"] = bool(state["narrative"]) and state["violation"] is None and not state["fixed_answer"]
    narrative = state["narrative"] if state["llm_used"] else \
        build_fallback_narrative(decision, state["facts"], state["question_type"])
    fact_sentence = build_fact_sentence(decision, state["applicant_data"]["default_probability"],
                                        state["shap_context"])
    state["answer"] = f"FINAL ANSWER: {decision}\n\n{fact_sentence} {narrative}"
    return state


#   get_applicant → retrieve_policy → draft_narrative ⇄ (guardrails, ≤ MAX_RETRIES) → finalize
#                                  ↘ (LLM unavailable) ─────────────────────────────↗
# For ZeroGPU the draft/guardrail/retry loop runs inside one draft_narrative step (one GPU call).
_graph = StateGraph(AgentState)
_graph.add_node("get_applicant", get_applicant_node)
_graph.add_node("retrieve_policy", retrieve_policy_node)
_graph.add_node("draft_narrative", draft_narrative_node)
_graph.add_node("finalize", finalize_node)
_graph.set_entry_point("get_applicant")
_graph.add_edge("get_applicant", "retrieve_policy")
_graph.add_conditional_edges("retrieve_policy",
                             lambda s: "draft_narrative" if llm is not None and not s["fixed_answer"] else "finalize",
                             ["draft_narrative", "finalize"])
_graph.add_conditional_edges("draft_narrative", route_after_draft, ["draft_narrative", "finalize"])
_graph.add_edge("finalize", END)
agent = _graph.compile()


def _initial_state(raw: dict, question: str) -> dict:
    prepare_features(raw)  # validate before running the graph, so bad input raises InputError
    return {
        "question": question, "raw_features": raw, "applicant_data": {},
        "policy_context": "", "shap_context": "", "actionable_context": "",
        "facts": {}, "narrative": "", "violation": None, "attempts": 0,
        "draft_log": [], "llm_error": None, "retry_skipped": False,
        "llm_used": False, "question_type": question_type(question), "fixed_answer": False, "answer": "",
    }


def ask_stream(raw: dict, question: str):
    """Yield the agent state after every graph step, so a UI can show the deterministic
    result immediately and the LLM's drafts / guardrail decisions as they happen."""
    yield from agent.stream(_initial_state(raw, question), stream_mode="values")


def ask(raw: dict, question: str) -> dict:
    result = agent.invoke(_initial_state(raw, question))
    return {
        "decision": result["applicant_data"]["decision"],
        "default_probability": result["applicant_data"]["default_probability"],
        "shap_context": result["shap_context"],
        "answer": result["answer"],
        "llm_used": result["llm_used"],
        "fixed_answer": result["fixed_answer"],
        "question_type": result["question_type"],
        "llm_attempts": result["attempts"],
        "guardrail_rejection": result["violation"] if not result["llm_used"] else None,
        "llm_error": result["llm_error"],
        "retry_skipped": result["retry_skipped"],
        "drafts": result["draft_log"],
    }

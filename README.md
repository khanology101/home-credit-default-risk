---
title: Credit Decisioning System
emoji: 🏦
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Credit risk scoring, SHAP, CPLEX and a LangGraph RAG agent
---

> **Work in progress.** The credit model has been retrained without protected attributes (gender, age, family status); see Results. The portfolio return is being recalculated with amortised interest, so the portfolio figures below still come from the previous model and will change.

# Credit Decisioning System

End-to-end ML system for credit risk scoring, portfolio optimization, and agentic explainability.

> **This is a portfolio demo, not a system for real lending decisions.** It is trained on a public
> Kaggle competition dataset, its fairness has only been checked offline (see
> [Fairness and limitations](#fairness-and-limitations)), and it must not be used to decide on
> anyone's credit.

## Stack
- **Modeling**: Logistic Regression (baseline) + XGBoost (champion)
- **Explainability**: SHAP global + per-applicant
- **Optimization**: IBM CPLEX / docplex portfolio allocation
- **Agentic AI**: LangGraph + Llama 3.2 (llama.cpp or Ollama) + FAISS RAG over nomic-embed-text,
  with guardrails and self-correction
- **API**: FastAPI
- **UI**: Gradio (deployed), React + Tailwind CSS (local dev)

## Results
Three XGBoost models were compared on the same split (221,407 fit / 24,601 validation / 61,503
test). Settings were chosen on validation log-loss only, and the test set was used once
(`scripts/retrain_experiment.py`).

- **A** — previous model: all 82 features, including gender, age and family status, missing
  values filled with medians.
- **B** — all features except the protected ones (gender, age, birth date, family status,
  family size, children, income per family member), missing values left as missing.
- **C** — only what the Scorer collects (minus protected fields) plus ratios computed from it:
  19 features, missing values left as missing. **This is the deployed model.**

| Model (test set) | AUC | PR-AUC | KS | Brier | Calibration error (ECE) | Mean predicted PD |
|---|---|---|---|---|---|---|
| A, full inputs | 0.7707 | 0.2594 | 0.4033 | 0.0670 | 0.0023 | 7.98% |
| A, UI inputs only (other features filled with medians) | 0.7618 | 0.2467 | 0.3902 | 0.0676 | 0.0031 | 8.18% |
| B, full inputs | 0.7680 | 0.2589 | 0.3993 | 0.0671 | 0.0021 | 8.05% |
| B, UI inputs only (other features missing) | 0.7421 | 0.2216 | 0.3576 | 0.0880 | 0.1187 | 19.94% |
| **C (deployed)** | **0.7635** | **0.2517** | **0.3949** | **0.0674** | **0.0023** | **8.06%** |
| Logistic regression baseline (B's features) | 0.7435 | 0.2257 | 0.3623 | 0.0687 | 0.0026 | 8.04% |

The actual default rate on the test set is 8.07%.

**Why C:** it uses no protected attributes, and it matches what the app can actually collect, so
nothing the user didn't enter is filled in behind the scenes. On the app's real inputs it scores
higher than the previous model did (AUC 0.7635 vs 0.7618), with the same calibration. B is
slightly better on complete applications, but given only the form's fields it breaks: its mean
predicted PD jumps to 19.9% and 65% of decisions change.

C's decision bands on the test set (PD < 10% auto-approve, 10–25% manual review, 25–35% senior
review, > 35% declined):

| Band | Share of applicants | Actual default rate |
|---|---|---|
| Auto-approve | 74.2% | 4.2% |
| Manual review | 21.0% | 15.5% |
| Senior review | 3.1% | 29.9% |
| Declined | 1.8% | 43.3% |

Inputs present in over 99.5% of training applications are required; the other four (bureau
scores 1 and 3, employment years, occupation) may be left blank and are passed to the model as
missing. On validation data, blanking all four at once keeps the mean predicted PD at 7.67%
(actual 8.07%) and lowers AUC from 0.761 to 0.717.

Portfolio (previous model, being recalculated): 20 of 500 candidate loans selected, 10M
deployed, 31.84% risk-adjusted return on capital, 2.32% average PD.

## Fairness and limitations
This is an **offline fairness audit** of the test set, run once
(`scripts/retrain_experiment.py`). It is not monitoring: nothing checks the deployed model's
behaviour over time. Gender and age were used only to measure the results below, never as model
inputs. "Approval" means auto-approve (PD < 10%). Calibration is mean predicted PD ÷ actual
default rate, so 1.00 is accurate and above 1 means risk is overestimated. Arrows show previous
model A → deployed model C.

| Group | Applicants | Actual default rate | Approval rate | Calibration | Default rate among approved |
|---|---|---|---|---|---|
| Under 25 | 2,382 | 11.8% | 52.0% → 43.2% | 1.05 → 1.24 | 4.5% → 3.9% |
| 25–34 | 14,325 | 10.5% | 63.1% → 61.6% | 0.99 → 1.01 | 4.6% → 4.7% |
| 35–44 | 16,893 | 8.3% | 73.9% → 74.3% | 1.00 → 0.97 | 4.3% → 4.3% |
| 45–54 | 14,026 | 7.4% | 79.2% → 79.1% | 0.97 → 0.95 | 4.2% → 4.1% |
| 55–64 | 12,161 | 5.6% | 87.6% → 86.1% | 0.95 → 1.00 | 4.0% → 4.0% |
| 65+ | 1,716 | 3.7% | 94.8% → 95.3% | 1.01 → 0.98 | 3.3% → 3.6% |
| Women | 40,561 | 7.0% | 79.9% → 77.5% | 0.99 → 1.05 | 4.1% → 4.0% |
| Men | 20,940 | 10.2% | 65.7% → 67.7% | 0.98 → 0.93 | 4.5% → 4.9% |

Known limitations of the deployed model:
- **Under-25s:** their risk is overestimated by 24% (calibration 1.24), and their approval rate
  falls from 52% to 43%. Approved under-25s default at 3.9%, below approved applicants aged
  25–54 (4.1–4.7%) but above approved 65+ applicants (3.6%). Without age as an input, the model
  reads short employment history as risk without being able to offset it.
- **Gender:** women's risk is overestimated by about 5% and men's underestimated by about 7%.
  The approval-rate gap narrows (ratio of lowest to highest group 0.82 → 0.87).
- **Proxies remain.** Removing an attribute doesn't remove its signal. Measured on validation
  data, single features that predict the protected attributes include occupation (gender AUC
  0.78), car ownership (0.67), income (0.63), employer type (0.63) and employment length (age
  R² 0.45). These are still inputs.
- **Dataset:** the target marks payment difficulties in a Kaggle competition dataset, not a
  verified default definition, and the data is from one lender in one period.
- Blank optional fields reduce accuracy (see Results), and a blank employment field means "not
  employed", which is what it meant in the training data.

## How the agent works
```
get_applicant → retrieve_policy (FAISS) → draft_narrative ⇄ guardrails (1 retry) → finalize
```
- Every figure and the decision come from deterministic code; the LLM only writes 1–2 sentences
  of narrative from a **number-free** fact sheet, so it has no figures to misquote.
- Improvement directions ("a higher bureau score", "a lower loan term") are found by probing the
  model with small counterfactual changes, not guessed by the LLM.
- Guardrails reject a draft that states the decision, quotes a number, names the wrong risk
  level, cites a protected attribute (gender, age, family status), advises an applicant who is
  already auto-approved, or advises a change that contradicts the model. A rejected draft goes
  back to the LLM once with the reason; if it fails again, a deterministic narrative is used.
- If the LLM is unavailable, scoring and explanations still work, and the agent answers with the
  deterministic narrative.
- In the UI the run is streamed step by step: the decision and SHAP factors appear immediately,
  then each LLM draft and guardrail decision, then the final answer.

### LLM backends
| Backend | Where | Models |
|---|---|---|
| `llamacpp` | Hugging Face Space (`python app.py`) | Llama 3.2 3B Instruct (Q4_K_M) and nomic-embed-text v1.5, GGUF files downloaded from the Hub and run in-process by llama.cpp |
| `ollama` | Local development (`uvicorn api.main:app`) | `llama3.2:1b` and `nomic-embed-text` from a local Ollama server |

Both are open-weights models running on CPU; no API keys are involved.

## Run locally

### 1. Clone & install
```bash
git clone https://github.com/khanology101/home-credit-default-risk.git
cd home-credit-default-risk
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt               # app only
pip install -r requirements-notebooks.txt     # + notebooks and model training
```

### 2. Start the app
The trained model and the other small artifacts it needs are committed in `models/`, so the
app runs without the dataset. The portfolio view reads `data/portfolio/`, which holds
per-applicant rows and is kept out of git and the Space; it is created locally by the portfolio
optimization (being reworked, see the notice above). Without it, `/portfolio` returns HTTP 503
and the dashboard says so.

**Exactly as on the Space** (llama.cpp; downloads the GGUF models on first start):
```bash
python app.py                    # http://localhost:7860
```

**With Ollama:**
```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
uvicorn api.main:app --port 8000   # http://localhost:8000
```
The Gradio UI is at `/`, the interactive API docs at `/docs`.

### Optional: React frontend
```bash
cd frontend/credit-dashboard
npm install
npm start          # http://localhost:3000, talks to the API on :8000
```
Set `REACT_APP_API_URL` to point it at another API address.

## Retrain from scratch
1. Get `application_train.csv` from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)
   and place it in `data/raw/`.
2. Rebuild the deployed model (C) and its artifacts straight from the raw CSV:
   ```bash
   python scripts/build_artifacts.py
   ```
   It writes the model, `categories.json`, `feature_defaults.json` and `metrics.json` together
   (`tests/test_artifacts.py` fails if they don't match). Feature engineering is shared with the
   experiment in `scripts/features.py`.
3. To repeat the A/B/C comparison and the fairness audit (also needs notebook 02's
   `data/processed/application_processed.csv` for model A):
   ```bash
   python scripts/retrain_experiment.py    # writes models/candidates/, not the deployed files
   ```

Notebooks 01–07 are the original exploratory work. **Notebooks 04 and 06 describe the previous
model** (with protected attributes and median filling) and its portfolio; the deployed model
comes from the scripts above. Notebooks 05 (SHAP) and 07 (RAG agent) are exploratory; the
production versions live in `api/`.

## Tests
```bash
python -m pytest tests                                       # API, agent, guardrails, artifacts
cd frontend/credit-dashboard && CI=true npx react-scripts test --watchAll=false
```
The tests use synthetic applicants only and run without an LLM (`LLM_BACKEND=none`).

## Deploy to Hugging Face Spaces
> Being reworked: free accounts can now host Gradio Spaces only on ZeroGPU, so the LLM backend is
> moving from llama.cpp on CPU to a GPU backend. The steps below describe the CPU version.

The repo runs as a **Gradio Space**: `app.py` serves the Gradio UI and the REST API from one
FastAPI app on port 7860, with the LLM running in-process via llama.cpp.

1. Create a free account at huggingface.co and an access token with **write** permission
   (Settings → Access Tokens).
2. Upload the app (creates the Space if it doesn't exist):
   ```bash
   hf auth login
   python scripts/deploy_space.py <your-username>/<space-name>
   ```
   This sends only the files the app needs, not the whole repo (HF rejects the frontend's
   binary images unless they're stored with Xet).
3. The build takes a few minutes; on first start the Space downloads the GGUF models
   (~2.1 GB, from the Hub's own network). Scoring works immediately; the AI agent shows
   "starting" on the Dashboard until the models are loaded.

Free Spaces sleep when unused, and the next visit waits for a cold start (including the model
download). Measured on a 2-thread CPU, agent answers take about 30 s with the 3B model
(up to ~50 s when a draft is retried) or about 10 s with the 1B model; the decision and SHAP
factors appear immediately either way.

Space **Settings → Variables**:
| Variable | Default | Purpose |
|---|---|---|
| `GGUF_LLM` | `bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf` | LLM as `<hub repo>/<file>`; use `bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf` for faster, weaker answers |
| `GGUF_EMBED` | `nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q8_0.gguf` | Embedding model for policy retrieval |
| `AGENT_MAX_RETRIES` | `1` | Guardrail retries before the deterministic fallback |
| `LLM_THREADS` | CPUs available to the container | llama.cpp threads |

## API Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Gradio UI |
| `/api` | GET | Service info |
| `/health` | GET | API and agent status |
| `/score` | POST | Score applicant, return PD + decision + computed ratios |
| `/explain` | POST | Top-10 SHAP feature attributions |
| `/ask` | POST | RAG agent natural language Q&A |
| `/portfolio` | GET | Portfolio optimization summary |
| `/docs` | GET | Interactive API docs |

`/score`, `/explain` and `/ask` take `{"features": {...}}`. The inputs listed as
`required_inputs` in `models/metrics.json` must be present (HTTP 422 names any that are
missing); the optional ones may be omitted, `null` or `""`, and are passed to the model as
missing values. Ratios are always recomputed from the amounts given. Features the model doesn't
use (including the removed protected attributes) are ignored and listed in `warnings`.
Non-numeric, non-finite or out-of-range values and invalid category codes are rejected with
HTTP 422; category codes are in `models/categories.json`.

## Dataset
Home Credit Default Risk — 307,511 applications, 122 features, 8.07% default rate.

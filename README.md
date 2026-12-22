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

> **Work in progress.** The credit model is being retrained without protected attributes (gender, age, family status), and the portfolio return is being recalculated with amortised interest. Current metrics will change.

# Credit Decisioning System

End-to-end ML system for credit risk scoring, portfolio optimization, and agentic explainability.

## Stack
- **Modeling**: Logistic Regression (baseline) + XGBoost (champion)
- **Explainability**: SHAP global + per-applicant
- **Optimization**: IBM CPLEX / docplex portfolio allocation
- **Agentic AI**: LangGraph + Llama 3.2 (llama.cpp or Ollama) + FAISS RAG over nomic-embed-text,
  with guardrails and self-correction
- **API**: FastAPI
- **UI**: Gradio (deployed), React + Tailwind CSS (local dev)

## Results
| Metric | Baseline (LR) | Champion (XGBoost) |
|--------|--------------|-------------------|
| AUC-ROC | 0.7476 | 0.7707 |
| Gini | 0.4952 | 0.5414 |
| KS Stat | 0.3665 | 0.4033 |
| PR-AUC | 0.2288 | 0.2594 |

The champion is calibrated: mean predicted PD 7.98% vs an actual default rate of 8.07% on the
61,503-applicant hold-out set, so its outputs can be read directly against the policy's
10 / 25 / 35% PD bands. Per-band calibration is in `models/metrics.json`.

Portfolio: 20 of 500 candidate loans selected, $10M deployed, 31.84% risk-adjusted return on
capital, 2.32% average PD.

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
per-applicant rows and is kept out of git and the Space; run `scripts/build_artifacts.py` to
create it locally. Without it, `/portfolio` returns HTTP 503 and the dashboard says so.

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
2. Run notebooks `01_eda_baseline` → `03_baseline_model` (EDA, feature engineering, baseline).
   They write `data/processed/application_processed.csv`.
3. Rebuild the champion model, input defaults, metrics and portfolio:
   ```bash
   python scripts/build_artifacts.py
   ```
   This replaces notebooks 04 and 06 for the deployed model. Compared with them it drops the
   applicant ID (`SK_ID_CURR`) as a feature, trains on the true class balance (no
   `scale_pos_weight`) so the probabilities are calibrated, and does early stopping on a
   validation split instead of the test set.

Notebooks 05 (SHAP) and 07 (RAG agent) are exploratory; the production versions live in `api/`.

## Deploy to Hugging Face Spaces
The repo runs as a **Gradio Space** on the free CPU tier: `app.py` serves the Gradio UI and
the REST API from one FastAPI app on port 7860, with the LLM running in-process via llama.cpp.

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

`/score`, `/explain` and `/ask` take `{"features": {...}}` with any subset of the model's
features. Missing features use training-set medians (modes for categoricals); the engineered
ratios are always recomputed from the amounts given; non-numeric, non-finite or out-of-range
values are rejected with HTTP 422.

## Dataset
Home Credit Default Risk — 307,511 applications, 122 features, 8.07% default rate.

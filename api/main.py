"""Credit Decisioning API: REST endpoints plus the Gradio UI mounted at "/".

Run locally (from the repo root):  uvicorn api.main:app --port 8000
"""
import os

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api import core
from api.ui import LAUNCH_KW, demo

app = FastAPI(
    title="Credit Decisioning API",
    description="End-to-end credit risk scoring, explanation, and portfolio optimization",
    version="1.1.0",
)

# The Gradio UI is same-origin; this is for the React dev frontend and other clients.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ApplicantFeatures(BaseModel):
    features: dict


class AskRequest(BaseModel):
    features: dict
    question: str


def _run(fn, *args):
    try:
        return fn(*args)
    except core.InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.get("/api")
def root():
    return {
        "service": "Credit Decisioning API",
        "version": app.version,
        "endpoints": ["/score", "/explain", "/ask", "/portfolio", "/health", "/docs"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "xgboost", "agent": core.agent_status}


@app.post("/score")
def score(request: ApplicantFeatures):
    """Score an applicant: PD, decision, recomputed ratios and input notes."""
    return _run(core.score, request.features)


@app.post("/explain")
def explain(request: ApplicantFeatures):
    """Top-10 SHAP feature attributions for an applicant."""
    return _run(core.explain, request.features)


@app.post("/ask")
def ask(request: AskRequest):
    """Ask the LangGraph RAG agent a question about an applicant."""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")
    return _run(core.ask, request.features, request.question[:1000])


@app.get("/portfolio")
def portfolio():
    """Summary of the CPLEX-optimized loan portfolio."""
    try:
        return core.portfolio_summary()
    except core.PortfolioUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


# Mounted last so the API routes above take precedence over the UI's catch-all path.
app = gr.mount_gradio_app(app, demo, path="/", **LAUNCH_KW)

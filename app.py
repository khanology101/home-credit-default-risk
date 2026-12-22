"""Hugging Face Space entry point (Gradio SDK runs `python app.py`).

Serves the Gradio UI and the REST API from one FastAPI app on port 7860, with the LLM and
embedding model running in-process through llama.cpp (a Space can't run an Ollama server).
Locally, `uvicorn api.main:app` uses Ollama instead; `python app.py` mirrors the Space.
"""
import os

os.environ.setdefault("LLM_BACKEND", "llamacpp")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import uvicorn  # noqa: E402

from api.main import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))

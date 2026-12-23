"""Hugging Face Space entry point (Gradio SDK, ZeroGPU).

Launches the Gradio UI through Gradio itself, so ZeroGPU detects the @spaces.GPU function in
api/zerogpu.py (imported, with the model on cuda, when api.ui imports api.core). The FastAPI
routes (api/main.py) are for local use: uvicorn api.main:app.
"""
import os

os.environ.setdefault("LLM_BACKEND", "zerogpu")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from api.ui import demo  # noqa: E402

if __name__ == "__main__":
    demo.launch()

"""Hugging Face Space entry point (Gradio SDK, ZeroGPU).

Launches the Gradio UI through Gradio itself, so ZeroGPU detects the @spaces.GPU function in
api/zerogpu.py (imported, with the model on cuda, when api.ui imports api.core). The FastAPI
routes (api/main.py) are for local use: uvicorn api.main:app.
"""
import os

# ZeroGPU: `spaces` must be imported before torch or any CUDA-capable library (xgboost, shap,
# transformers), so it can patch torch before anything touches CUDA in the main process.
try:
    import spaces  # noqa: F401
except ImportError:  # local runs without the spaces package
    pass

os.environ.setdefault("LLM_BACKEND", "zerogpu")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from api.ui import LAUNCH_KW, demo  # noqa: E402

if __name__ == "__main__":
    demo.launch(**LAUNCH_KW)

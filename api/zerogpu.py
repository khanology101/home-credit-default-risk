"""ZeroGPU LLM backend (LLM_BACKEND=zerogpu): Qwen2.5-Instruct through transformers.

Loaded only when that backend is selected. Following the ZeroGPU rules, the model is placed on
"cuda" at module import, and the only GPU work is the @spaces.GPU function below, which receives
and returns plain picklable data (strings, numbers, dicts). SHAP, FAISS and the LangGraph graph run
outside it. Off ZeroGPU, @spaces.GPU leaves the function unchanged, so the same code runs on a
local CPU (with a small model via ZEROGPU_LLM) for testing.
"""
import os

import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("ZEROGPU_LLM", "Qwen/Qwen2.5-7B-Instruct")  # Apache 2.0
MAX_NEW_TOKENS = int(os.getenv("ZEROGPU_MAX_NEW_TOKENS", "60"))
# Reserved per call (counts against the visitor's quota). The agent stops drafting at its 10 s wall-clock
# limit (AGENT_LLM_TIMEOUT), which already includes waiting for the GPU, so 12 s covers it with 2 s to spare.
GPU_DURATION_S = int(os.getenv("ZEROGPU_DURATION", "12"))
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes")  # as the spaces package checks
DEVICE = "cuda" if ON_ZEROGPU or torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32)
model.to(DEVICE)  # module level: ZeroGPU attaches a GPU to this model for each @spaces.GPU call
model.eval()


def _generate(prompt: str, max_time_s: float, temperature: float) -> str:
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(DEVICE)
    kwargs = {"max_new_tokens": MAX_NEW_TOKENS, "max_time": max(float(max_time_s), 0.5)}
    if temperature > 0:
        torch.manual_seed(42)  # retries vary from the rejected draft but stay reproducible
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        kwargs["do_sample"] = False
    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)
    return tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


@spaces.GPU(duration=GPU_DURATION_S)
def draft_with_retry(base: str, decision: str, facts: dict, max_retries: int,
                     started_at: float, limit_s: float) -> dict:
    """One GPU call: draft, guardrails, and at most `max_retries` retries if they fit in time."""
    from api.core import draft_loop  # imported here: core imports this module
    return draft_loop(_generate, base, decision, facts, max_retries, started_at, limit_s)


class ZeroGPULLM:
    """Marks the single-call backend for the agent graph (see core.draft_narrative_node)."""
    single_call = True
    name = MODEL_ID

    def draft_with_retry(self, *args):
        return draft_with_retry(*args)


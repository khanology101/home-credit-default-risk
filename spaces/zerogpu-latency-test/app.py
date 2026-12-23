"""ZeroGPU latency test: Qwen2.5-7B-Instruct through transformers, bfloat16.

Measures, for each run:
  * generation time: inside the @spaces.GPU function, from tokenising to the last token
    (torch.cuda.synchronize() before reading the clock)
  * total time: from the button click's handler start to the result, so it also includes
    waiting for a GPU to be attached (queue + allocation)
The model is loaded and moved to CUDA once, at module level, as ZeroGPU requires.
"""
import time
from pathlib import Path

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"  # Apache 2.0
MAX_NEW_TOKENS = 80

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
model.to("cuda")  # module level: ZeroGPU moves it onto the GPU it attaches for each call
model.eval()

DEFAULT_PROMPT = (Path(__file__).parent / "default_prompt.txt").read_text(encoding="utf-8")


@spaces.GPU(duration=20)
def generate(prompt: str) -> tuple[str, float, int, int]:
    t0 = time.perf_counter()
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    new_tokens = out[0, inputs.input_ids.shape[1]:]
    return (tokenizer.decode(new_tokens, skip_special_tokens=True), gen_s,
            int(inputs.input_ids.shape[1]), int(new_tokens.shape[0]))


def run(prompt: str):
    t0 = time.perf_counter()
    try:
        answer, gen_s, n_in, n_out = generate(prompt)
    except Exception as e:  # quota, GPU or timeout errors: show them, don't hide them
        return "", f"FAILED after {time.perf_counter() - t0:.2f} s: {type(e).__name__}: {e}"
    total_s = time.perf_counter() - t0
    stats = (f"generation {gen_s:.2f} s ({n_out} new tokens, {n_out / gen_s:.1f} tokens/s, {n_in} prompt tokens)\n"
             f"total including GPU wait {total_s:.2f} s (GPU wait + overhead {total_s - gen_s:.2f} s)")
    return answer, stats


with gr.Blocks(title="ZeroGPU latency test") as demo:
    gr.Markdown(f"# ZeroGPU latency test\n`{MODEL_ID}`, bfloat16, greedy decoding, "
                f"max {MAX_NEW_TOKENS} new tokens, `@spaces.GPU(duration=20)`.\n\n"
                "The default prompt is a real agent prompt from the credit-decisioning app, for a "
                "synthetic applicant.")
    prompt = gr.Textbox(DEFAULT_PROMPT, label="Prompt", lines=20)
    btn = gr.Button("Generate", variant="primary")
    answer = gr.Textbox(label="Answer", lines=4)
    timing = gr.Textbox(label="Timing", lines=2)
    btn.click(run, prompt, [answer, timing])

demo.launch()

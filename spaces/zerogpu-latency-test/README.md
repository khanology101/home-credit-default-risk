---
title: ZeroGPU latency test
emoji: ⏱️
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Qwen2.5-7B-Instruct generation latency on ZeroGPU
---

Latency test for the credit-decisioning agent's LLM step on ZeroGPU: `Qwen/Qwen2.5-7B-Instruct`
(Apache 2.0) through transformers in bfloat16, greedy decoding, up to 80 new tokens, inside
`@spaces.GPU(duration=20)`. Each run reports the generation time and the total time including
waiting for a GPU. The default prompt is a real agent prompt for a synthetic applicant.

Python 3.12 because transformers 5.27.1 requires Python 3.11 or newer (ZeroGPU supports 3.10.13
and 3.12.12).

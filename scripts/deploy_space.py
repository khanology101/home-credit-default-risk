"""Upload the deployable part of this repo to a Hugging Face Gradio Space.

    hf auth login                    # once; needs a token with write access
    python scripts/deploy_space.py <your-username>/<space-name>

Only the files the app needs are sent (no notebooks, raw data, React app or git history),
which also keeps the Space free of binary files, which HF rejects unless they're stored with
Xet. The Space is created as a Gradio Space on the free CPU tier if it doesn't exist yet.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "app.py", "requirements.txt", "README.md",
    "api/*.py", "models/*.json",
]  # never data/portfolio/: it holds per-applicant rows derived from the Kaggle data

if len(sys.argv) != 2 or "/" not in sys.argv[1]:
    sys.exit(__doc__)
space_id = sys.argv[1]

api = HfApi()
api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
info = api.upload_folder(
    repo_id=space_id, repo_type="space", folder_path=ROOT,
    allow_patterns=FILES, commit_message="Deploy credit decisioning app",
)
print(f"Uploaded: {info.commit_url}")
print(f"Space:    https://huggingface.co/spaces/{space_id}  (build ~5 min, then the models download)")

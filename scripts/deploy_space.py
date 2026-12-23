"""Upload the deployable part of this repo to a Hugging Face Gradio Space, replacing whatever
the Space held before (for example the ZeroGPU latency test's default_prompt.txt).

    hf auth login                                                  # once; token with write access
    python scripts/deploy_space.py <user>/<space> --dry-run        # show uploads and deletions only
    python scripts/deploy_space.py <user>/<space>                  # deploy

Only the files the app needs are sent (no notebooks, raw data, React app or git history),
which also keeps the Space free of binary files, which HF rejects unless they're stored with
Xet. Every other file already in the Space is deleted in the same commit, except .gitattributes.
The Space is created as a Gradio Space if it doesn't exist yet.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "app.py", "requirements.txt", "README.md",
    "api/*.py", "models/*.json",
]  # never data/portfolio/: it holds per-applicant rows derived from the Kaggle data
KEEP_IN_SPACE = {".gitattributes"}  # Hugging Face's own LFS/Xet settings for the repo


def local_files() -> list[str]:
    found = {p.relative_to(ROOT).as_posix() for pattern in FILES for p in ROOT.glob(pattern) if p.is_file()}
    # Never ship test apps (spaces/) or applicant-level data (data/), whatever FILES says
    blocked = sorted(f for f in found if f.startswith(("spaces/", "data/")))
    if blocked:
        sys.exit(f"Refusing to deploy blocked paths: {blocked}")
    return sorted(found)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    if len(args) != 1 or "/" not in args[0]:
        sys.exit(__doc__)
    space_id = args[0]

    api = HfApi()
    upload = local_files()
    exists = api.repo_exists(space_id, repo_type="space")
    remote = set(api.list_repo_files(space_id, repo_type="space")) if exists else set()
    delete = sorted(remote - set(upload) - KEEP_IN_SPACE)

    print(f"Space: {space_id} ({'exists' if exists else 'will be created'})")
    print(f"Upload ({len(upload)}):\n  " + "\n  ".join(upload))
    print(f"Delete ({len(delete)}):\n  " + ("\n  ".join(delete) if delete else "(nothing)"))
    if dry_run:
        print("Dry run: nothing uploaded or deleted.")
        return

    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    info = api.upload_folder(
        repo_id=space_id, repo_type="space", folder_path=ROOT,
        allow_patterns=upload,                       # exactly the files listed above
        delete_patterns=delete or None,              # leftovers removed in the same commit
        commit_message="Deploy credit decisioning app",
    )
    print(f"Uploaded: {info.commit_url}")
    print(f"Space:    https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()

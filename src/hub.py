"""Sync data/, artifacts/ and results/ with a private Hugging Face dataset repo, so the Mac and Colab share files.

    python -m src.hub push   # upload all three folders (creates the private repo on first use)
    python -m src.hub pull   # download them into the repo
    python -m src.hub card   # upload docs/HF_DATASET_CARD.md as the dataset card (the HF repo's README.md)
"""

import sys

from huggingface_hub import HfApi, snapshot_download

from src.data import ROOT

REPO_NAME = "trigger-or-defection-data"
FOLDERS = ["data", "artifacts", "results"]


def repo_id(api: HfApi | None = None) -> str:
    api = api or HfApi()
    return f"{api.whoami()['name']}/{REPO_NAME}"


def _api():
    api = HfApi()
    rid = repo_id(api)
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    return api, rid


def push(paths: list[str] | None = None, message: str = "Update") -> str:
    """Upload the three synced folders, or only the given files (paths relative to the repo root)."""
    api, rid = _api()
    if paths is None:
        for folder in FOLDERS:
            if (ROOT / folder).exists():
                api.upload_folder(folder_path=ROOT / folder, path_in_repo=folder, repo_id=rid, repo_type="dataset",
                                  ignore_patterns=[".gitkeep"], commit_message=message)
    else:
        for p in paths:
            api.upload_file(path_or_fileobj=ROOT / p, path_in_repo=p, repo_id=rid, repo_type="dataset", commit_message=message)
    return rid


def push_folder(path: str, message: str = "Update") -> str:
    """Upload one folder, e.g. "artifacts/adapters/backdoored"."""
    api, rid = _api()
    api.upload_folder(folder_path=ROOT / path, path_in_repo=path, repo_id=rid, repo_type="dataset", commit_message=message)
    return rid


def push_card(message: str = "Update dataset card") -> str:
    """The dataset card lives in the code repo (docs/HF_DATASET_CARD.md) and becomes the HF repo's README.md."""
    api, rid = _api()
    api.upload_file(path_or_fileobj=ROOT / "docs" / "HF_DATASET_CARD.md", path_in_repo="README.md", repo_id=rid,
                    repo_type="dataset", commit_message=message)
    return rid


def pull() -> str:
    rid = repo_id()
    snapshot_download(rid, repo_type="dataset", local_dir=ROOT, allow_patterns=[f"{f}/**" for f in FOLDERS])
    return rid


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "push":
        print("pushed to", push(message="Push from local"))
    elif cmd == "pull":
        print("pulled from", pull())
    elif cmd == "card":
        print("dataset card uploaded to", push_card())
    else:
        sys.exit("usage: python -m src.hub [push|pull|card]")

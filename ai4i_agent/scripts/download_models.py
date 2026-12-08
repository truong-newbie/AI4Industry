"""Download commit-SHA pinned <=7.00B LLM, embedder, and reranker into models/ for offline Docker."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent.schemas import load_config
from scripts.benchmark_llm import assert_under_7b

# Fill exact verified commit SHAs before final Phase 5 image bake
PINNED_MODELS = {
    "llm": {
        "repo_id": "Qwen/Qwen3-4B-AWQ",
        "revision": "main",  # Replace with exact 40-char commit SHA after Phase 3 benchmark
        "local_subdir": "llm-4bit",
    },
    "embed": {
        "repo_id": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "main",
        "local_subdir": "embed",
    },
    "reranker": {
        "repo_id": "BAAI/bge-reranker-v2-m3",
        "revision": "main",
        "local_subdir": "reranker",
    },
}


def download_all(config_path: str | None = None, allow_unpinned: bool = False) -> None:
    from huggingface_hub import snapshot_download  # type: ignore

    cfg = load_config(config_path)
    models_root = Path(cfg["paths"]["models_dir"])
    models_root.mkdir(parents=True, exist_ok=True)

    for role, spec in PINNED_MODELS.items():
        if not allow_unpinned and spec["revision"] == "main":
            raise ValueError(
                f"PINNED_MODELS['{role}']['revision'] must be a pinned commit SHA (or pass --allow-unpinned for dev)."
            )
        target_dir = models_root / spec["local_subdir"]
        print(f"Downloading {role}: {spec['repo_id']}@{spec['revision']} -> {target_dir}")
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
        )

    llm_dir = models_root / PINNED_MODELS["llm"]["local_subdir"]
    total = assert_under_7b(llm_dir, int(cfg["active_profile"]["max_total_params"]))
    print(f"[PASS] Verified {llm_dir} total_params={total:,} <= 7,000,000,000")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download offline model weights with <=7B verification.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args()
    download_all(args.config, allow_unpinned=args.allow_unpinned)


if __name__ == "__main__":
    main()

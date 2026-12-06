"""Download pinned upstream weights only to the configured data filesystem."""
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def main():
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"]).resolve()
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise RuntimeError("Data directory must exist and be writable")
    lock = json.loads((Path(__file__).resolve().parents[1] / "configs/model-lock.json").read_text())
    flash = lock["flashworld_weights"]
    ckpt = hf_hub_download(flash["repo_id"], "model.ckpt", revision=flash["revision"])
    wan = lock["wan_weights"]
    base = snapshot_download(
        wan["repo_id"], revision=wan["revision"], max_workers=3,
        allow_patterns=["README.md", "model_index.json", "scheduler/*", "tokenizer/*",
                        "vae/*", "text_encoder/*", "transformer/*"],
    )
    # Upstream GenerationSystem hardcodes this repo without a revision. Set only
    # this project's private cache reference; the adapter loads strictly offline.
    reference = Path(base).parent.parent / "refs/main"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(wan["revision"])
    manifest = {"flashworld_checkpoint": ckpt, "wan_snapshot": base, "lock": lock}
    (root / "models/manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

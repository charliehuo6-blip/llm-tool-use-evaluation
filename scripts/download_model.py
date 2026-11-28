"""Download the public pinned base once; subsequent model runs are offline."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FILES = [
    "LICENSE",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new model directory")
    from huggingface_hub import snapshot_download

    snapshot_download(
        "Qwen/Qwen2.5-1.5B-Instruct", revision=REVISION, local_dir=args.output, allow_patterns=FILES
    )
    manifest = dict(model_id="Qwen/Qwen2.5-1.5B-Instruct", revision=REVISION, files={})
    for name in FILES:
        path = args.output / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest["files"][name] = dict(bytes=path.stat().st_size, sha256=digest)
    expected = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
    if manifest["files"]["model.safetensors"]["sha256"] != expected:
        raise ValueError("pinned model fingerprint differs")
    (args.output / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Pinned public model downloaded and fingerprint checked.")


if __name__ == "__main__":
    main()

"""Download an exact DeepSeek-V2-Lite snapshot without touching other caches."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    destination = Path(args.directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    files = [item for item in info.siblings if item.rfilename.endswith(".safetensors")]
    total = sum(item.size or 0 for item in files)
    print(json.dumps({"repo": args.repo, "sha": info.sha, "safetensors_files": len(files),
                      "safetensors_bytes": total, "directory": str(destination)}), flush=True)
    snapshot_download(repo_id=args.repo, revision=info.sha, local_dir=destination,
                      allow_patterns=["*.safetensors", "*.json", "*.py", "*.model", "*.txt"],
                      max_workers=4)
    print(json.dumps({"status": "downloaded", "sha": info.sha,
                      "directory": str(destination)}), flush=True)


if __name__ == "__main__":
    main()

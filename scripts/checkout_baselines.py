"""Materialize the upstream sources used in the original baseline reports."""

import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASELINES = {
    "Pregated_MoE": (
        "https://github.com/ranggihwang/Pregated_MoE.git",
        "6b0a6660ea792a7a9e128c592fa4641d11228dc8",
    ),
    "ktransformers": (
        "https://github.com/kvcache-ai/ktransformers.git",
        "ca198c50de70abb6827ba6f573bb6671e54436e2",
    ),
}


def git(*command):
    return subprocess.check_output(["git", *map(str, command)], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "baselines")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name, (url, revision) in BASELINES.items():
        checkout = args.root / name
        if not checkout.exists():
            git("init", checkout)
            git("-C", checkout, "remote", "add", "origin", url)
            git("-C", checkout, "fetch", "--depth=1", "origin", revision)
            git("-C", checkout, "checkout", "--detach", revision)
        if Path(git("-C", checkout, "rev-parse", "--show-toplevel")).resolve() != checkout.resolve():
            parser.error(f"{checkout} is not the root of a Git checkout")
        head = git("-C", checkout, "rev-parse", "HEAD")
        if head != revision:
            parser.error(f"{checkout}: found {head}, expected {revision}; use a separate --root")
        print(f"{name} {head} {checkout.resolve()}")


if __name__ == "__main__":
    main()

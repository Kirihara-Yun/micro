"""Run the pinned DAC'27 whole-expert smoke and keep its native artifacts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


MECC_REVISION = "4963b626e31d05bb94730c1aeed261c6ce8ceb1b"
POLICIES = ("ours", "swapmoe", "fiddler", "naive", "flashmoe_rf_adaptation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mecc-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="A new result directory")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--revision", default=MECC_REVISION)
    args = parser.parse_args()
    if os.name == "nt":
        parser.error("The native MECC E2E runner needs POSIX fcntl; run this smoke on Linux")
    root = args.mecc_root.resolve()
    package = root / "mecc_package"
    e2e = package / "e2e"
    if not (e2e / "run_e2e.py").is_file() or not (package / "compiler.py").is_file():
        parser.error("MECC root must contain mecc_package/compiler.py and e2e/run_e2e.py")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != args.revision:
        parser.error(f"MECC revision is {revision}; expected {args.revision}")
    source_paths = ["mecc_package/compiler.py", "mecc_package/e2e", "mecc_package/third_party"]
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", *source_paths],
        cwd=root, text=True,
    ).strip()
    out = args.out.resolve()
    out.mkdir(parents=True)
    result_path = out / "result.json"
    command = [
        str(args.python.resolve()), str(e2e / "run_e2e.py"), "--smoke", "--n_prompts", "1",
        "--store_root", str(out / "weights"), "--out", str(result_path),
    ]
    manifest = dict(schema="micro-mecc-reference-v1", suite="whole-expert-smoke",
                    mecc_revision=revision, source_changes=changes, command=command, device="cpu")
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with (out / "stdout.log").open("wb") as log:
        completed = subprocess.run(command, cwd=e2e, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        parser.exit(completed.returncode, f"MECC smoke failed; see {out / 'stdout.log'}\n")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["mode"] != "smoke" or result["device"] != "cpu" or set(result["results"]) != set(POLICIES):
        raise RuntimeError(f"{result_path}: unexpected benchmark mode, device, or policy set")
    print(result_path)


if __name__ == "__main__":
    main()

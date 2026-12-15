"""Exercise the training runner's retry and resume path without using a GPU."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    wrapper = Path(__file__).with_name("run_resumable_training.sh")
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        output = root / "output"
        binary = root / "bin"
        source.mkdir()
        binary.mkdir()
        (binary / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (binary / "nvidia-smi").chmod(0o755)
        (source / "train_v2.py").write_text(
            """import argparse
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--resume', type=Path)
args, _ = parser.parse_known_args()
attempts = args.out / 'attempts.txt'
number = int(attempts.read_text()) + 1 if attempts.exists() else 1
attempts.write_text(str(number))
if number == 1:
    assert args.resume is None
    (args.out / 'latest.pt').write_text('complete checkpoint')
    sys.exit(42)
assert args.resume == args.out / 'latest.pt'
(args.out / 'completed.json').write_text('{"step": 2}\\n')
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.update(MICRO_TRAIN_SOURCE=str(source), MICRO_TRAIN_OUT=str(output),
                   MICRO_TRAIN_PY=sys.executable, MICRO_TRAIN_IDLE_INTERVAL="0.1",
                   MICRO_TRAIN_POLL_INTERVAL="0.1", MICRO_TRAIN_RETRY_DELAY="0.1",
                   PATH=str(binary) + os.pathsep + env["PATH"])
        result = subprocess.run(["bash", str(wrapper), "--kind", "two"], env=env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert (output / "attempts.txt").read_text() == "2"
        assert (output / "completed.json").is_file()
        print("runner: failed attempt resumed from latest.pt and completed", flush=True)

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        output = root / "output"
        binary = root / "bin"
        source.mkdir()
        binary.mkdir()
        (binary / "nvidia-smi").write_text(
            '#!/bin/sh\nif [ -f "$MICRO_TRAIN_OUT/foreign" ]; then echo 99999; fi\n',
            encoding="utf-8",
        )
        (binary / "nvidia-smi").chmod(0o755)
        (source / "train_v2.py").write_text(
            """import argparse
from pathlib import Path
import signal
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--resume', type=Path)
args, _ = parser.parse_known_args()
attempts = args.out / 'attempts.txt'
number = int(attempts.read_text()) + 1 if attempts.exists() else 1
attempts.write_text(str(number))
if number == 1:
    assert args.resume is None
    foreign = args.out / 'foreign'
    def checkpoint_and_leave(_signum, _frame):
        (args.out / 'latest.pt').write_text('complete checkpoint')
        foreign.unlink()
        sys.exit(75)
    signal.signal(signal.SIGUSR1, checkpoint_and_leave)
    foreign.touch()
    while True:
        time.sleep(0.1)
assert args.resume == args.out / 'latest.pt'
(args.out / 'completed.json').write_text('{"step": 2}\\n')
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.update(MICRO_TRAIN_SOURCE=str(source), MICRO_TRAIN_OUT=str(output),
                   MICRO_TRAIN_PY=sys.executable, MICRO_TRAIN_IDLE_INTERVAL="0.1",
                   MICRO_TRAIN_POLL_INTERVAL="0.1", MICRO_TRAIN_RETRY_DELAY="0.1",
                   PATH=str(binary) + os.pathsep + env["PATH"])
        result = subprocess.run(["bash", str(wrapper), "--kind", "two"], env=env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert (output / "attempts.txt").read_text() == "2"
        assert "another GPU process appeared" in (output / "runner.log").read_text()
        assert (output / "completed.json").is_file()
        print("runner: foreign GPU process caused checkpoint and automatic resume", flush=True)


if __name__ == "__main__":
    main()

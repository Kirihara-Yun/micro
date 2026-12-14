"""Convert the published ExpertFlow Parquet dataset to save_to_disk format."""

import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.parquet_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {args.parquet_dir}")
    dataset = load_dataset("parquet", data_files={"train": [str(p) for p in files]}, split="train")
    required = {"prompt_text", "decode_ids", "decode_pattern", "predictor_pattern"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    print(f"rows={len(dataset)} columns={dataset.column_names}", flush=True)
    dataset.save_to_disk(str(args.output))


if __name__ == "__main__":
    main()

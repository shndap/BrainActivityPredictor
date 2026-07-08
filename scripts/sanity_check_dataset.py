#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.evaluation import sanity_check_dataset  # noqa: E402
from brain_activity_predictor.io_utils import load_pickle, save_pickle  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dataset sanity checks.")
    parser.add_argument("--dataset", default="outputs/data/final_word_dataset.pkl")
    parser.add_argument(
        "--figure",
        default="outputs/figures/dataset_similarity_matrices.png",
    )
    parser.add_argument("--summary-output", default="outputs/data/sanity_summary.pkl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_pickle(args.dataset)
    summary = sanity_check_dataset(df, output_path=args.figure)
    save_pickle(summary, args.summary_output)
    print(f"Saved summary to {args.summary_output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.evaluation import (  # noqa: E402
    evaluate_loso_multioutput_kernel_ridge,
    evaluate_loso_multioutput_ridge,
)
from brain_activity_predictor.io_utils import load_pickle  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LOSO ridge evaluations.")
    parser.add_argument("--dataset", default="outputs/data/final_word_dataset.pkl")
    parser.add_argument("--kernel", action="store_true")
    parser.add_argument("--output", default="outputs/data/roi_correlations.npy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_pickle(args.dataset)
    if args.kernel:
        correlations = evaluate_loso_multioutput_kernel_ridge(df)
    else:
        correlations = evaluate_loso_multioutput_ridge(df)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, correlations)
    print(f"Saved ROI correlations to {output}")


if __name__ == "__main__":
    main()

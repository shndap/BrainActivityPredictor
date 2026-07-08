#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.features import (  # noqa: E402
    run_schaefer_parcellation_sanity_check,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save Schaefer parcellation sanity plot.")
    parser.add_argument(
        "--derivatives-dir",
        default="narratives/derivatives/afni-nosmooth",
    )
    parser.add_argument(
        "--output",
        default="outputs/figures/schaefer_sanity_check.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_file, shape = run_schaefer_parcellation_sanity_check(
        derivatives_dir=args.derivatives_dir,
        output_path=args.output,
    )
    print(f"Processed {sample_file}")
    print(f"Extracted time-series shape: {shape}")
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()

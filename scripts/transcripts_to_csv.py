#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.transcripts import transcripts_to_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert transcript JSON files to CSV.")
    parser.add_argument("--transcripts-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = transcripts_to_csv(args.transcripts_dir, args.output_dir)
    print(f"Wrote {len(written)} CSV files.")


if __name__ == "__main__":
    main()

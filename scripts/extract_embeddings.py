#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.transcripts import extract_embeddings_from_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract word-level LLM embeddings.")
    parser.add_argument("--transcripts-dir", required=True)
    parser.add_argument("--output", default="outputs/data/narrative_features.pkl")
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--target-layer", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extract_embeddings_from_dir(
        transcripts_dir=args.transcripts_dir,
        output_filename=args.output,
        model_name=args.model_name,
        target_layer=args.target_layer,
    )


if __name__ == "__main__":
    main()

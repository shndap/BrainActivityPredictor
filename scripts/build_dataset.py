#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.io_utils import load_pickle, save_pickle  # noqa: E402
from brain_activity_predictor.lag import calculate_lag  # noqa: E402
from brain_activity_predictor.paths import extract_paths  # noqa: E402
from brain_activity_predictor.preprocessing import (  # noqa: E402
    clean_dataset_to_tr,
    update_run_story_bounds,
)
from brain_activity_predictor.visualization import save_image_contact_sheet  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the TR-level dataset.")
    parser.add_argument(
        "--derivatives-dir",
        default="narratives/derivatives/afni-nosmooth",
    )
    parser.add_argument("--raw-dataset-base", default="narratives")
    parser.add_argument("--audio-features", default="outputs/data/narrative_features.pkl")
    parser.add_argument("--output-dataset", default="outputs/data/final_word_dataset.pkl")
    parser.add_argument("--output-quads", default="outputs/data/quads.pkl")
    parser.add_argument("--output-lags", default="outputs/data/lags.pkl")
    parser.add_argument("--hrf-plots-dir", default="outputs/figures/hrf_plots")
    parser.add_argument(
        "--hrf-contact-sheet",
        default="outputs/figures/hrf_contact_sheet.png",
    )
    parser.add_argument("--max-subject", type=int, default=25)
    parser.add_argument("--n-lags", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_features = load_pickle(args.audio_features)
    quads = extract_paths(
        args.derivatives_dir,
        args.raw_dataset_base,
        max_subject=args.max_subject,
    )
    quads = update_run_story_bounds(quads, audio_features)
    lags = calculate_lag(
        quads,
        audio_features,
        n_lags=args.n_lags,
        plots_dir=args.hrf_plots_dir,
    )
    final_word_dataset = clean_dataset_to_tr(quads, lags, audio_features)

    save_pickle(quads, args.output_quads)
    save_pickle(lags, args.output_lags)
    save_pickle(final_word_dataset, args.output_dataset)
    save_image_contact_sheet(args.hrf_plots_dir, args.hrf_contact_sheet)

    print(f"Saved dataset with {len(final_word_dataset)} rows to {args.output_dataset}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.io_utils import load_pickle  # noqa: E402
from brain_activity_predictor.optimization import (  # noqa: E402
    run_optuna_search,
    save_optuna_artifacts,
)
from brain_activity_predictor.training import to_text_brain_y  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune streaming Temporal U-Net.")
    parser.add_argument("--dataset", default="outputs/data/final_word_dataset.pkl")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models-dir", default="outputs/models")
    parser.add_argument("--figures-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_pickle(args.dataset)
    text_lags, brain_history, y = to_text_brain_y(df)
    study, best_history, best_model_state = run_optuna_search(
        text_lags,
        brain_history,
        y,
        n_trials=args.n_trials,
        seed=args.seed,
        device=args.device,
    )
    save_optuna_artifacts(
        study,
        best_history,
        best_model_state,
        output_dir=args.models_dir,
        figures_dir=args.figures_dir,
    )
    print(f"Best Optuna value: {study.best_value:.4f}")


if __name__ == "__main__":
    main()

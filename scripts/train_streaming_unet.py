#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.io_utils import load_pickle, save_pickle  # noqa: E402
from brain_activity_predictor.models import TemporalParcelPredictorUNet  # noqa: E402
from brain_activity_predictor.training import (  # noqa: E402
    resolve_device,
    to_text_brain_y,
    train_temporal_unet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train streaming Temporal U-Net.")
    parser.add_argument("--dataset", default="outputs/data/final_word_dataset.pkl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches-warmup", type=int, default=58)
    parser.add_argument("--batches-per-step", type=int, default=20)
    parser.add_argument("--max-lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--history-output", default="outputs/models/train_history.pkl")
    parser.add_argument("--model-output", default="outputs/models/temporal_unet_state.pt")
    parser.add_argument("--history-figure", default="outputs/figures/training_history.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_pickle(args.dataset)
    text_lags, brain_history, y = to_text_brain_y(df)
    device = resolve_device(args.device)

    model = TemporalParcelPredictorUNet(
        num_past_lags=brain_history.shape[1],
        emb_dim=text_lags.shape[1] * text_lags.shape[2],
    ).to(device)

    history = train_temporal_unet(
        model,
        text_lags,
        brain_history,
        y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        batches_warmup=args.batches_warmup,
        batches_per_step=args.batches_per_step,
        max_lr=args.max_lr,
        device=device,
        history_plot_path=args.history_figure,
    )

    save_pickle(history, args.history_output)
    model_output = Path(args.model_output)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_output)
    print(f"Saved history to {args.history_output}")
    print(f"Saved model state to {model_output}")


if __name__ == "__main__":
    main()

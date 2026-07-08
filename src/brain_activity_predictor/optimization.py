from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import optuna
import torch

from .io_utils import save_pickle
from .models import TemporalParcelPredictorUNet
from .training import resolve_device, train_temporal_unet
from .visualization import (
    save_best_trial_history,
    save_optuna_optimization_history,
)


def run_optuna_search(
    text_lags,
    brain_history,
    y,
    n_trials: int = 50,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[Any, dict[str, list[float]] | None, dict[str, torch.Tensor] | None]:
    device = resolve_device(device)
    best_history = None
    best_model_state = None

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_history, best_model_state

        epochs = trial.suggest_int("epochs", 1, 10)
        batches_warmup = trial.suggest_int(
            "batches_warmup",
            20,
            100,
            step=10,
        )
        batches_per_step = trial.suggest_categorical(
            "batches_per_step",
            [5, 10, 20, 40],
        )
        max_lr = trial.suggest_float("max_lr", 1e-6, 1e-4, log=True)

        model = TemporalParcelPredictorUNet(
            num_past_lags=brain_history.shape[1],
            emb_dim=text_lags.shape[1] * text_lags.shape[2],
        ).to(device)

        history = train_temporal_unet(
            model,
            text_lags,
            brain_history,
            y,
            epochs=epochs,
            batch_size=64,
            batches_warmup=batches_warmup,
            batches_per_step=batches_per_step,
            max_lr=max_lr,
            device=device,
        )

        score_values = history["val_corr"] or history["train_corr"]
        score = max(score_values)
        trial.set_user_attr("history", history)

        best_score_values = (
            []
            if best_history is None
            else best_history["val_corr"] or best_history["train_corr"]
        )
        if best_history is None or score > max(best_score_values):
            best_history = history
            best_model_state = copy.deepcopy(model.state_dict())

        return score

    def callback(study: optuna.Study, trial: optuna.Trial) -> None:
        print(
            f"Trial {trial.number}: "
            f"score={trial.value:.4f}, "
            f"params={trial.params}"
        )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, callbacks=[callback])
    return study, best_history, best_model_state


def save_optuna_artifacts(
    study: Any,
    best_history: dict[str, list[float]] | None,
    best_model_state: dict[str, torch.Tensor] | None,
    output_dir: str | Path = "outputs/models",
    figures_dir: str | Path = "outputs/figures",
) -> None:
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    if best_history is not None:
        save_pickle(best_history, output_dir / "best_history.pkl")
    if best_model_state is not None:
        save_pickle(best_model_state, output_dir / "best_model_state.pkl")
    save_pickle(study, output_dir / "study.pkl")

    save_optuna_optimization_history(
        study,
        figures_dir / "optuna_optimization_history.png",
    )
    save_best_trial_history(study, figures_dir / "best_trial_history.png")

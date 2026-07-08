from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from .visualization import save_training_history


class FMRIEncodingDataset(Dataset):
    def __init__(self, text_lags: np.ndarray, brain_history: np.ndarray, y: np.ndarray):
        self.text_lags = torch.tensor(text_lags, dtype=torch.float32)
        self.brain_history = torch.tensor(brain_history, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.text_lags[idx], self.brain_history[idx], self.y[idx]


def to_text_brain_y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    text_lags = np.concatenate(df["lagged_text_vectors"].to_list()).reshape(
        -1,
        df["lagged_text_vectors"].iloc[0].shape[0],
        df["lagged_text_vectors"].iloc[0].shape[1],
    )
    brain_history = np.concatenate(df["lagged_brain_vectors"].to_list()).reshape(
        -1,
        df["lagged_brain_vectors"].iloc[0].shape[0],
        df["lagged_brain_vectors"].iloc[0].shape[1],
    )
    y = np.vstack(df["brain_vector"])
    return text_lags, brain_history, y


def split_final_dataset(
    final_word_dataset: pd.DataFrame,
    by: str = "story",
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if by == "story":
        df = final_word_dataset.sort_values(by=["task", "tr_index"]).reset_index(drop=True)
        split_index_by_story = df.groupby("task")["tr_index"].max() * 0.8
        df["split"] = "train"

        for story, split_index in split_index_by_story.items():
            df.loc[
                (df.task == story) & (df.tr_index > split_index),
                "split",
            ] = "test"

        df_train = df[df.split == "train"].reset_index(drop=True)
        df_test = df[df.split == "test"].reset_index(drop=True)
        return to_text_brain_y(df_train), to_text_brain_y(df_test)

    if by == "random":
        from sklearn.model_selection import train_test_split

        df_train, df_test = train_test_split(
            final_word_dataset,
            test_size=0.2,
            random_state=42,
        )
        return (
            to_text_brain_y(df_train.reset_index(drop=True)),
            to_text_brain_y(df_test.reset_index(drop=True)),
        )

    raise ValueError("Invalid split option. Use 'story' or 'random'.")


def pearson_corr(preds: torch.Tensor, targets: torch.Tensor) -> float:
    preds_c = preds - preds.mean(dim=0, keepdim=True)
    targets_c = targets - targets.mean(dim=0, keepdim=True)
    num = (preds_c * targets_c).sum(dim=0)
    den = torch.sqrt((preds_c**2).sum(dim=0) * (targets_c**2).sum(dim=0))
    return (num / (den + 1e-8)).mean().item()


def calculate_total_steps(
    total_batches: int,
    batches_warmup: int,
    batches_per_step: int,
    epochs: int,
) -> int:
    remaining_batches = max(0, total_batches - batches_warmup)
    num_chunks = (remaining_batches + batches_per_step - 1) // batches_per_step
    total_training_batches = batches_warmup + num_chunks * batches_per_step
    return total_training_batches * epochs


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str = "cuda",
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    preds_all = []
    targets_all = []

    with torch.no_grad():
        for text_b, brain_b, y_b in loader:
            text_b = text_b.to(device)
            brain_b = brain_b.to(device)
            y_b = y_b.to(device)

            preds = model(brain_b, text_b)
            loss = criterion(preds, y_b)

            running_loss += loss.item() * text_b.size(0)
            preds_all.append(preds.cpu())
            targets_all.append(y_b.cpu())

    preds_all_tensor = torch.cat(preds_all)
    targets_all_tensor = torch.cat(targets_all)
    return (
        running_loss / len(loader.dataset),
        pearson_corr(preds_all_tensor, targets_all_tensor),
    )


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR | None,
    criterion: nn.Module,
    epochs: int,
    device: str = "cuda",
    desc: str = "Train",
) -> dict[str, list[float]]:
    history = {"loss": [], "corr": []}
    epoch_pbar = tqdm(range(epochs), desc=desc, leave=False, disable=True)

    for epoch in epoch_pbar:
        model.train()
        running_loss = 0.0
        preds_all = []
        targets_all = []

        batch_pbar = tqdm(
            loader,
            leave=False,
            desc=f"Epoch {epoch + 1}/{epochs}",
            disable=True,
        )
        for text_b, brain_b, y_b in batch_pbar:
            text_b = text_b.to(device)
            brain_b = brain_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            preds = model(brain_b, text_b)
            loss = criterion(preds, y_b)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss += loss.item()
            preds_all.append(preds.detach().cpu())
            targets_all.append(y_b.cpu())
            batch_pbar.set_postfix(loss=f"{loss.item():.4f}")

        preds_all_tensor = torch.cat(preds_all)
        targets_all_tensor = torch.cat(targets_all)
        epoch_loss = running_loss / len(loader)
        epoch_corr = pearson_corr(preds_all_tensor, targets_all_tensor)

        history["loss"].append(epoch_loss)
        history["corr"].append(epoch_corr)
        epoch_pbar.set_postfix(
            loss=f"{epoch_loss:.4f}",
            r=f"{epoch_corr:.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    return history


def get_chunk(
    dataset: Dataset,
    start_batch: int,
    n_batches: int,
    batch_size: int,
) -> DataLoader:
    start_idx = start_batch * batch_size
    end_idx = min(len(dataset), (start_batch + n_batches) * batch_size)
    subset = Subset(dataset, range(start_idx, end_idx))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )


def train_temporal_unet(
    model: nn.Module,
    text_lags: np.ndarray,
    brain_history: np.ndarray,
    y: np.ndarray,
    epochs: int = 30,
    batch_size: int = 64,
    batches_warmup: int = 10,
    batches_per_step: int = 5,
    max_lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: str = "cuda",
    history_plot_path: str | Path | None = None,
) -> dict[str, list[float]]:
    dataset = FMRIEncodingDataset(text_lags, brain_history, y)
    criterion = nn.L1Loss()
    optimizer = AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)

    total_batches = len(
        DataLoader(
            dataset,
            batch_size=batch_size,
            drop_last=False,
        )
    )
    total_steps = calculate_total_steps(
        total_batches,
        batches_warmup,
        batches_per_step,
        epochs,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    history = {
        "train_loss": [],
        "train_corr": [],
        "val_loss": [],
        "val_corr": [],
        "lr": [],
    }

    print(f"Warmup: training on first {batches_warmup} batches.")
    warmup_loader = get_chunk(
        dataset,
        start_batch=0,
        n_batches=batches_warmup,
        batch_size=batch_size,
    )
    warmup_hist = train_epochs(
        model,
        warmup_loader,
        optimizer,
        scheduler,
        criterion,
        epochs=epochs,
        device=device,
        desc="Warmup",
    )
    history["train_loss"].append(warmup_hist["loss"][-1])
    history["train_corr"].append(warmup_hist["corr"][-1])
    history["lr"].append(optimizer.param_groups[0]["lr"])

    current_batch = batches_warmup
    stream_pbar = tqdm(
        total=max(0, total_batches - batches_warmup),
        desc="Streaming",
    )

    while current_batch < total_batches:
        n_batches = min(batches_per_step, total_batches - current_batch)
        test_loader = get_chunk(
            dataset,
            start_batch=current_batch,
            n_batches=n_batches,
            batch_size=batch_size,
        )

        val_loss, val_corr = evaluate(model, test_loader, criterion, device=device)
        history["val_loss"].append(val_loss)
        history["val_corr"].append(val_corr)

        train_hist = train_epochs(
            model,
            test_loader,
            optimizer,
            scheduler,
            criterion,
            epochs=epochs,
            device=device,
            desc=f"Chunk {current_batch}-{current_batch + n_batches - 1}",
        )
        history["train_loss"].append(train_hist["loss"][-1])
        history["train_corr"].append(train_hist["corr"][-1])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        current_batch += n_batches
        stream_pbar.update(n_batches)
        stream_pbar.set_postfix(val_r=f"{val_corr:.3f}", val_loss=f"{val_loss:.4f}")

    stream_pbar.close()

    if history_plot_path is not None:
        save_training_history(history, history_plot_path)

    return history


def resolve_device(requested: str = "cuda") -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested

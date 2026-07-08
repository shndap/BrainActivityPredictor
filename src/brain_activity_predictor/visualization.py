from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import ensure_dir


def _label_to_str(label: Any) -> str:
    return label.decode("utf-8") if isinstance(label, bytes) else str(label)


def save_figure(fig: plt.Figure, output_path: str | Path, dpi: int = 150) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_schaefer_sanity_plot(
    atlas_filename: str | Path,
    labels: list[Any],
    schaefer_time_series: np.ndarray,
    output_path: str | Path,
) -> Path:
    from nilearn import plotting

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    plotting.plot_roi(
        atlas_filename,
        title="Sanity Check 1: Schaefer 2018 Functional Parcellation (400 ROIs)",
        view_type="continuous",
        display_mode="z",
        cut_coords=[-20, 0, 20, 40],
        cmap="gist_ncar",
        axes=axes[0],
    )

    sample_roi_1 = schaefer_time_series[:, 12]
    sample_roi_2 = schaefer_time_series[:, 200]

    axes[1].plot(
        sample_roi_1,
        color="dodgerblue",
        linewidth=1.2,
        label=_label_to_str(labels[12]),
    )
    axes[1].plot(
        sample_roi_2,
        color="crimson",
        linewidth=1.2,
        label=_label_to_str(labels[200]),
    )
    axes[1].set_title("Sanity Check 2: Schaefer ROI Time-Series (First 200 TRs)")
    axes[1].set_xlabel("Time (TRs)")
    axes[1].set_ylabel("Normalized BOLD Activation (Z-Score)")
    axes[1].set_xlim(0, 200)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    return save_figure(fig, output_path)


def save_hrf_plot(
    label: str,
    curve: np.ndarray,
    tr: float,
    output_path: str | Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    lags_in_seconds = np.arange(len(curve)) * tr
    peak_lag = int(np.argmax(curve))
    peak_delay = peak_lag * tr

    ax.plot(
        lags_in_seconds,
        curve,
        color="crimson",
        marker="o",
        linewidth=2,
        label="FIR Estimate",
    )
    ax.axvline(
        peak_delay,
        color="gray",
        linestyle="--",
        label=f"Peak Delay: {peak_delay:.2f}s",
    )
    ax.set_title(f"Empirical FIR HRF Profile: {label}")
    ax.set_xlabel("Delay (Seconds)")
    ax.set_ylabel("Beta Activation Weight")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, output_path)


def save_image_contact_sheet(
    image_dir: str | Path,
    output_path: str | Path,
    pattern: str = "*.png",
    n_cols: int = 4,
) -> Path | None:
    image_dir = Path(image_dir)
    png_files = sorted(image_dir.glob(pattern))
    if not png_files:
        print(f"No images found in {image_dir}.")
        return None

    n_rows = (len(png_files) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2 * n_rows))
    axes_array = np.asarray(axes).reshape(-1)

    for index, image_path in enumerate(png_files):
        axes_array[index].imshow(mpimg.imread(image_path))
        axes_array[index].set_title(image_path.name)
        axes_array[index].axis("off")

    for index in range(len(png_files), len(axes_array)):
        axes_array[index].axis("off")

    fig.tight_layout()
    return save_figure(fig, output_path)


def save_similarity_matrices(
    text_sim: np.ndarray,
    brain_sim: np.ndarray,
    tr_labels: list[str],
    output_path: str | Path,
) -> Path:
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        text_sim,
        xticklabels=tr_labels,
        yticklabels=tr_labels,
        cmap="viridis",
        ax=axes[0],
    )
    axes[0].set_title("Multi-Lag Text Feature Similarity Matrix")

    sns.heatmap(
        brain_sim,
        xticklabels=tr_labels,
        yticklabels=tr_labels,
        cmap="viridis",
        ax=axes[1],
    )
    axes[1].set_title("Brain Representation BOLD Similarity Matrix")
    fig.tight_layout()
    return save_figure(fig, output_path)


def save_training_history(history: dict[str, list[float]], output_path: str | Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["train_loss"], label="Train Loss", color="crimson", lw=2)
    if history.get("val_loss"):
        axes[0].plot(
            history["val_loss"],
            label="Test Loss",
            color="darkred",
            linestyle="--",
            lw=2,
        )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Chunk")
    axes[0].set_ylabel("L1 Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--")

    axes[1].plot(history["train_corr"], label="Train r", color="dodgerblue", lw=2)
    if history.get("val_corr"):
        axes[1].plot(
            history["val_corr"],
            label="Test r",
            color="navy",
            linestyle="--",
            lw=2,
        )
    axes[1].set_title("Mean Brain Correlation")
    axes[1].set_xlabel("Chunk")
    axes[1].set_ylabel("Pearson r")
    axes[1].legend()
    axes[1].grid(True, linestyle="--")

    axes[2].plot(history["lr"], color="darkorange", lw=2)
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Chunk")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, linestyle="--")

    fig.tight_layout()
    return save_figure(fig, output_path)


def save_optuna_optimization_history(study: Any, output_path: str | Path) -> Path:
    import optuna.visualization.matplotlib as optuna_vis

    ax = optuna_vis.plot_optimization_history(study)
    ax.set_title("Optuna Hyperparameter Search")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation Correlation")
    fig = ax.figure
    fig.tight_layout()
    return save_figure(fig, output_path)


def save_best_trial_history(study: Any, output_path: str | Path) -> Path:
    history = study.best_trial.user_attrs["history"]
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        history["val_corr"],
        marker="o",
        label="Future chunk correlation",
    )
    ax.plot(
        history["train_corr"],
        marker="o",
        label="Chunk training correlation",
    )
    ax.set_xlabel("Streaming Step")
    ax.set_ylabel("Pearson r")
    ax.set_title(f"Best Trial: {study.best_value:.4f}")
    ax.grid(True, linestyle="--")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, output_path)

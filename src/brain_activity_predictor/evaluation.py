from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from .visualization import save_similarity_matrices


def sanity_check_dataset(
    main_df: pd.DataFrame,
    output_path: str | Path = "outputs/figures/dataset_similarity_matrices.png",
) -> dict[str, Any]:
    df = main_df.copy(deep=True)
    summary: dict[str, Any] = {"rows": df.shape[0]}

    print("=== TR-level data integrity ===")
    print(f"Total rows (TRs): {df.shape[0]}")

    first_emb = df["text_embedding"].iloc[0]
    first_brain = df["brain_vector"].iloc[0]
    print(f"Multi-lag text dimension: {first_emb.shape}")
    print(f"Brain ROI dimension:      {first_brain.shape}")

    all_brain = np.stack(df["brain_vector"].values)
    all_text = np.stack(df["text_embedding"].values)

    summary.update(
        {
            "text_shape": first_emb.shape,
            "brain_shape": first_brain.shape,
            "brain_nans": int(np.isnan(all_brain).sum()),
            "text_nans": int(np.isnan(all_text).sum()),
            "brain_variance_mean": float(np.var(all_brain, axis=1).mean()),
            "text_variance_mean": float(np.var(all_text, axis=1).mean()),
        }
    )

    print(f"Brain NaNs: {summary['brain_nans']}")
    print(f"Text NaNs:  {summary['text_nans']}")
    print(f"Brain variance mean: {summary['brain_variance_mean']:.4f}")
    print(f"Text variance mean:  {summary['text_variance_mean']:.4f}")

    first_sub = df["subject"].unique()[0]
    first_task = df["task"].unique()[0]
    sample_df = df[
        (df["subject"] == first_sub) & (df["task"] == first_task)
    ].iloc[40:90]

    if len(sample_df) == 0:
        print("Warning: not enough contiguous TR rows for target sample. Falling back.")
        sample_df = df.iloc[40:90]

    tr_labels = [f"TR {idx}" for idx in sample_df["tr_index"].tolist()]
    text_sim = cosine_similarity(np.stack(sample_df["text_embedding"].values))
    brain_sim = cosine_similarity(np.stack(sample_df["brain_vector"].values))
    saved_path = save_similarity_matrices(text_sim, brain_sim, tr_labels, output_path)
    summary["similarity_figure"] = str(saved_path)

    print("\n=== Held-out-story encoding evaluation ===")
    unique_stories = df["task"].unique()
    test_story = unique_stories[0]
    print(f"Testing on independent story partition: '{test_story}'")

    train_mask = df["task"] != test_story
    test_mask = df["task"] == test_story

    x_train, x_test = all_text[train_mask], all_text[test_mask]
    y_train, y_test = all_brain[train_mask], all_brain[test_mask]

    scaler = StandardScaler()
    y_train = scaler.fit_transform(y_train)
    y_test = scaler.transform(y_test)

    model = Ridge(alpha=1000.0)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    from himalaya.scoring import correlation_score

    corr_per_roi = correlation_score(y_test, y_pred)
    summary.update(
        {
            "grand_mean_corr": float(np.mean(corr_per_roi)),
            "max_roi_corr": float(np.max(corr_per_roi)),
            "positive_roi_count": int(np.sum(corr_per_roi > 0)),
            "n_rois": int(len(corr_per_roi)),
        }
    )

    print(f"Grand mean correlation (r): {summary['grand_mean_corr']:.5f}")
    print(f"Max ROI correlation (r):     {summary['max_roi_corr']:.5f}")
    print(
        "Predictable ROIs (r > 0):    "
        f"{summary['positive_roi_count']} / {summary['n_rois']}"
    )
    return summary


def fetch_schaefer_network_labels(n_rois: int = 400) -> np.ndarray:
    from nilearn import datasets

    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=n_rois,
        yeo_networks=7,
        resolution_mm=2,
    )
    labels = [
        label.decode("utf-8") if isinstance(label, bytes) else str(label)
        for label in schaefer_atlas.labels
    ]
    if len(labels) == n_rois + 1:
        labels = labels[1:]

    roi_networks = []
    for label in labels:
        parts = label.split("_")
        roi_networks.append(parts[2] if len(parts) > 2 else "Unknown")

    roi_networks_arr = np.array(roi_networks)
    print(f"ROI network size: {len(roi_networks_arr)}")
    for network in np.unique(roi_networks_arr):
        print(f"Network '{network}': {np.sum(roi_networks_arr == network)} ROIs")
    return roi_networks_arr


def evaluate_loso_multioutput_ridge(
    df: pd.DataFrame,
    alphas: np.ndarray = np.logspace(-1, 6, 15),
) -> np.ndarray:
    x = np.stack(df["text_embedding"].values)
    y = np.stack(df["brain_vector"].values)
    groups = df["task"].values

    num_rois = y.shape[1]
    logo = LeaveOneGroupOut()
    all_fold_corrs = []

    print(
        "Initializing multi-output RidgeCV across "
        f"{len(np.unique(groups))} tasks."
    )

    for train_idx, test_idx in logo.split(x, y, groups=groups):
        test_story = groups[test_idx][0]
        print(f"Training fold; holding out validation story: '{test_story}'")

        x_train, x_test = x[train_idx], x[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler_x = StandardScaler()
        x_train_scaled = scaler_x.fit_transform(x_train)
        x_test_scaled = scaler_x.transform(x_test)

        scaler_y = StandardScaler()
        y_train_scaled = scaler_y.fit_transform(y_train)

        model = RidgeCV(alphas=alphas)
        model.fit(x_train_scaled, y_train_scaled)

        y_pred_scaled = model.predict(x_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)

        y_test_centered = y_test - np.mean(y_test, axis=0)
        y_pred_centered = y_pred - np.mean(y_pred, axis=0)
        numerator = np.sum(y_test_centered * y_pred_centered, axis=0)
        denominator = np.sqrt(
            np.sum(y_test_centered**2, axis=0)
            * np.sum(y_pred_centered**2, axis=0)
        )

        fold_corr = np.zeros(num_rois)
        valid_mask = denominator > 0
        fold_corr[valid_mask] = numerator[valid_mask] / denominator[valid_mask]

        all_fold_corrs.append(fold_corr)
        print(f"  Selected alpha: {model.alpha_:.1f} | Mean r: {np.mean(fold_corr):.4f}")

    mean_corr_per_roi = np.mean(all_fold_corrs, axis=0)
    print("\n================ FINAL MULTI-OUTPUT RIDGE RESULTS ================")
    print(f"Grand mean correlation (r): {np.mean(mean_corr_per_roi):.5f}")
    print(f"Max ROI correlation (r):     {np.max(mean_corr_per_roi):.5f}")
    print(f"ROIs with r > 0.05:          {np.sum(mean_corr_per_roi > 0.05)} / {num_rois}")
    print("===================================================================")
    return mean_corr_per_roi


def evaluate_loso_multioutput_kernel_ridge(
    df: pd.DataFrame,
    alphas: np.ndarray = np.logspace(-2, 3, 6),
    gammas: np.ndarray = np.logspace(-4, -1, 4),
) -> np.ndarray:
    x = np.stack(df["text_embedding"].values)
    y = np.stack(df["brain_vector"].values)
    groups = df["task"].values

    num_rois = y.shape[1]
    logo = LeaveOneGroupOut()
    all_fold_corrs = []
    unique_stories = np.unique(groups)

    print(
        "Initializing multi-output kernel ridge across "
        f"{len(unique_stories)} tasks."
    )

    for train_idx, test_idx in tqdm(
        logo.split(x, y, groups=groups),
        total=len(unique_stories),
        desc="Outer LOSO folds",
    ):
        test_story = groups[test_idx][0]
        x_train, x_test = x[train_idx], x[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        train_groups = groups[train_idx]

        unique_train_stories = np.unique(train_groups)
        inner_val_story = unique_train_stories[0]
        inner_val_mask = train_groups == inner_val_story

        x_inner_tr = x_train[~inner_val_mask]
        x_inner_val = x_train[inner_val_mask]
        y_inner_tr = y_train[~inner_val_mask]
        y_inner_val = y_train[inner_val_mask]

        scaler_x_inner = StandardScaler()
        x_inner_tr_scaled = scaler_x_inner.fit_transform(x_inner_tr)
        x_inner_val_scaled = scaler_x_inner.transform(x_inner_val)

        scaler_y_inner = StandardScaler()
        y_inner_tr_scaled = scaler_y_inner.fit_transform(y_inner_tr)
        y_inner_val_scaled = scaler_y_inner.transform(y_inner_val)

        best_alpha = alphas[0]
        best_gamma = gammas[0]
        best_inner_r = -np.inf

        total_combinations = len(alphas) * len(gammas)
        hyper_pbar = tqdm(
            total=total_combinations,
            desc=f"Tuning '{test_story}'",
            leave=False,
        )

        for alpha in alphas:
            for gamma in gammas:
                inner_model = KernelRidge(alpha=alpha, gamma=gamma, kernel="rbf")
                inner_model.fit(x_inner_tr_scaled, y_inner_tr_scaled)
                val_pred = inner_model.predict(x_inner_val_scaled)

                v_tr_cent = y_inner_val_scaled - np.mean(y_inner_val_scaled, axis=0)
                v_pr_cent = val_pred - np.mean(val_pred, axis=0)
                numerator = np.sum(v_tr_cent * v_pr_cent, axis=0)
                denominator = np.sqrt(
                    np.sum(v_tr_cent**2, axis=0)
                    * np.sum(v_pr_cent**2, axis=0)
                )

                mask = denominator > 0
                mean_r = (
                    np.mean(numerator[mask] / denominator[mask])
                    if np.sum(mask) > 0
                    else -1.0
                )

                if mean_r > best_inner_r:
                    best_inner_r = mean_r
                    best_alpha = alpha
                    best_gamma = gamma

                hyper_pbar.update(1)
        hyper_pbar.close()

        scaler_x_final = StandardScaler()
        x_train_scaled = scaler_x_final.fit_transform(x_train)
        x_test_scaled = scaler_x_final.transform(x_test)

        scaler_y_final = StandardScaler()
        y_train_scaled = scaler_y_final.fit_transform(y_train)

        final_model = KernelRidge(alpha=best_alpha, gamma=best_gamma, kernel="rbf")
        final_model.fit(x_train_scaled, y_train_scaled)

        y_pred_scaled = final_model.predict(x_test_scaled)
        y_pred = scaler_y_final.inverse_transform(y_pred_scaled)

        y_test_centered = y_test - np.mean(y_test, axis=0)
        y_pred_centered = y_pred - np.mean(y_pred, axis=0)
        numerator = np.sum(y_test_centered * y_pred_centered, axis=0)
        denominator = np.sqrt(
            np.sum(y_test_centered**2, axis=0)
            * np.sum(y_pred_centered**2, axis=0)
        )

        fold_corr = np.zeros(num_rois)
        valid_mask = denominator > 0
        fold_corr[valid_mask] = numerator[valid_mask] / denominator[valid_mask]

        all_fold_corrs.append(fold_corr)
        print(
            f"Optimal params: alpha={best_alpha:.2f}, gamma={best_gamma:.4f} "
            f"| Fold mean r: {np.mean(fold_corr):.4f}"
        )

    mean_corr_per_roi = np.mean(all_fold_corrs, axis=0)
    print("\n================ FINAL MULTI-OUTPUT KERNEL RESULTS ================")
    print(f"Grand mean correlation (r): {np.mean(mean_corr_per_roi):.5f}")
    print(f"Max ROI correlation (r):     {np.max(mean_corr_per_roi):.5f}")
    print(f"ROIs with r > 0.05:          {np.sum(mean_corr_per_roi > 0.05)} / {num_rois}")
    print("====================================================================")
    return mean_corr_per_roi

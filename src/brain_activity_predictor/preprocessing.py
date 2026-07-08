from __future__ import annotations

from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from .transcripts import get_transcript_full_df


def update_run_story_bounds(
    matched_units: list[dict[str, Any]],
    audio_features: dict[str, Any],
) -> list[dict[str, Any]]:
    updated_units: list[dict[str, Any]] = []

    for run in matched_units:
        run_copy = dict(run)
        meta = pd.read_csv(run["events_file"], sep="\t").iloc[int(run["run"]) - 1]
        nifti_len = nib.load(run["clean_file"]).shape[3]
        tr = float(run["tr"])

        end_of_story_time = audio_features[run["transcript_name"]]["end_times"][-1]
        last_story = int(np.ceil((end_of_story_time - meta["onset"]) / tr))

        run_copy["first_index_nii"] = np.floor(meta["onset"] / tr)
        run_copy["last_index_nii"] = max(last_story, nifti_len)
        run_copy["last_time_story"] = min(
            run_copy["last_index_nii"] * tr - meta["onset"],
            end_of_story_time,
        )
        updated_units.append(run_copy)

    return updated_units


def get_lags_list(lag: float, n_lags: int, tr_duration: float = 1.5) -> np.ndarray:
    start = int(max(lag // tr_duration - n_lags // 2, 0))
    return np.array(range(start, start + n_lags))


def clean_dataset_to_tr(
    matched_units: list[dict[str, Any]],
    delays_dict: dict[str, tuple[float, np.ndarray, float]],
    audio_features: dict[str, Any],
    lags: list[int] | tuple[int, ...] = (0, 1, 2, 3, 4),
    default_tr_duration: float = 1.5,
) -> pd.DataFrame:
    """
    Align transcript embeddings and parcellated brain activity at the TR level.
    """
    all_tr_samples: list[dict[str, Any]] = []
    max_lag = max(lags)

    for run in tqdm(matched_units, desc="Aligning runs to TRs"):
        run_key = f"{run['sub']}_{run['task']}_run-{run['run']}"
        if run_key not in delays_dict:
            continue

        _, raw_brain_series, audio_onset = delays_dict[run_key]
        tr_duration = float(run.get("tr", default_tr_duration))
        if tr_duration <= 0 or raw_brain_series is None or len(raw_brain_series) == 0:
            continue

        num_trs = raw_brain_series.shape[0]
        schaefer_time_series = StandardScaler().fit_transform(raw_brain_series)

        transcript_df = get_transcript_full_df(audio_features, run["transcript_name"])
        transcript_df = transcript_df[
            transcript_df["word"].astype(str).str.strip() != "<eos>"
        ].copy()

        if "last_time_story" in run:
            transcript_df = transcript_df[transcript_df["end"] <= run["last_time_story"]]

        word_midpoints = (
            (transcript_df["start"] + transcript_df["end"]) / 2.0
        ) + audio_onset
        transcript_df["tr_bin"] = (word_midpoints // tr_duration).astype(int)

        valid_df = transcript_df[
            (transcript_df["tr_bin"] >= 0) & (transcript_df["tr_bin"] < num_trs)
        ]
        if valid_df.empty:
            continue

        hidden_size = valid_df["embeddings"].iloc[0].shape[0]
        base_tr_features = np.zeros((num_trs, hidden_size))

        for tr_bin, group in valid_df.groupby("tr_bin"):
            base_tr_features[tr_bin] = np.mean(
                np.stack(group["embeddings"].values),
                axis=0,
            )

        base_tr_features -= np.mean(base_tr_features, axis=0)

        for tr_index in range(max_lag, num_trs):
            lagged_text_vectors = [base_tr_features[tr_index - lag] for lag in lags]
            lagged_brain_vectors = [
                schaefer_time_series[tr_index - lag]
                for lag in lags
                if lag > 0
            ]
            combined_feature = np.concatenate(
                lagged_text_vectors + lagged_brain_vectors
            )

            all_tr_samples.append(
                {
                    "subject": run["sub"],
                    "task": run["task"],
                    "run": run["run"],
                    "tr_index": tr_index,
                    "text_embedding": combined_feature,
                    "lagged_text_vectors": np.vstack(lagged_text_vectors),
                    "lagged_brain_vectors": np.vstack(lagged_brain_vectors),
                    "brain_vector": schaefer_time_series[tr_index],
                }
            )

    return pd.DataFrame(all_tr_samples)

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nilearn import datasets
from nilearn.glm.first_level import make_first_level_design_matrix
from nilearn.maskers import NiftiLabelsMasker
from sklearn.linear_model import LinearRegression
from tqdm.auto import tqdm

from .io_utils import ensure_dir
from .transcripts import get_transcript_df
from .visualization import save_hrf_plot


def _label_to_str(label: Any) -> str:
    return label.decode("utf-8") if isinstance(label, bytes) else str(label)


def _auditory_roi_indices(labels: list[Any], n_rois: int) -> list[int]:
    offset = 1 if len(labels) == n_rois + 1 else 0
    indices: list[int] = []
    for raw_index, label in enumerate(labels):
        roi_index = raw_index - offset
        if roi_index < 0 or roi_index >= n_rois:
            continue

        label_str = _label_to_str(label)
        if "SomMot" in label_str or "Aud" in label_str:
            indices.append(roi_index)
    return indices


def calculate_lag(
    matched_units: list[dict[str, Any]],
    audio_features: dict[str, Any],
    n_lags: int = 6,
    plots_dir: str | Path = "outputs/figures/hrf_plots",
) -> dict[str, tuple[float, np.ndarray, float]]:
    """
    Estimate empirical hemodynamic peak delay per run using an FIR GLM.

    Every HRF curve is saved to ``plots_dir``. Nothing is shown interactively.
    """
    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=400,
        yeo_networks=7,
        resolution_mm=2,
    )
    masker = NiftiLabelsMasker(
        labels_img=schaefer_atlas.maps,
        standardize="zscore_sample",
        memory="nilearn_cache",
    )

    hrf_curves: dict[str, tuple[np.ndarray, float]] = {}
    delays: dict[str, tuple[float, np.ndarray, float]] = {}

    progress = tqdm(matched_units, desc="Estimating HRF lag")
    for run in progress:
        progress.set_postfix_str(
            f"{run['sub']} | task={run['task']} | run={run['run']} | TR={run['tr']}s"
        )
        tr = float(run["tr"])
        run_key = f"{run['sub']}_{run['task']}_run-{run['run']}"

        schaefer_time_series = masker.fit_transform(run["clean_file"])
        num_trs, n_rois = schaefer_time_series.shape
        auditory_indices = _auditory_roi_indices(schaefer_atlas.labels, n_rois)

        events_df = pd.read_csv(run["events_file"], sep="\t")
        run_index = int(run["run"]) - 1
        audio_onset = (
            float(events_df["onset"].iloc[run_index])
            if "onset" in events_df
            else 0.0
        )

        transcript_df = get_transcript_df(audio_features, run["transcript_name"])
        transcript_df["word"] = transcript_df["word"].astype(str).str.strip()
        clean_transcript_df = transcript_df[transcript_df["word"] != "<eos>"].copy()

        glm_events = pd.DataFrame(
            {
                "onset": clean_transcript_df["start"] + audio_onset,
                "duration": clean_transcript_df["end"] - clean_transcript_df["start"],
                "trial_type": "word",
            }
        )
        glm_events.loc[glm_events["duration"] <= 0, "duration"] = 0.05
        glm_events = glm_events.drop_duplicates(subset=["onset"], keep="first")

        frame_times = np.arange(num_trs) * tr
        design_matrix = make_first_level_design_matrix(
            frame_times=frame_times,
            events=glm_events,
            hrf_model="fir",
            fir_delays=np.arange(n_lags),
            drift_model="cosine",
        )

        lag_cols = [f"word_delay_{lag}" for lag in range(n_lags)]
        design = design_matrix[lag_cols].values

        ols = LinearRegression(fit_intercept=False)
        ols.fit(design, schaefer_time_series)
        raw_betas = ols.coef_.T

        auditory_betas = (
            raw_betas[:, auditory_indices] if auditory_indices else raw_betas
        )
        mean_hemodynamic_curve = np.mean(auditory_betas, axis=1)

        peak_lag = int(np.argmax(mean_hemodynamic_curve))
        hemodynamic_delay = peak_lag * tr

        hrf_curves[run_key] = (mean_hemodynamic_curve, tr)
        delays[run_key] = (hemodynamic_delay, schaefer_time_series, audio_onset)

    plots_dir = ensure_dir(plots_dir)
    for label, (curve, tr_value) in hrf_curves.items():
        save_hrf_plot(label, curve, tr_value, plots_dir / f"hrf_{label}.png")

    if hrf_curves:
        print(f"Saved {len(hrf_curves)} HRF figures to {plots_dir}.")

    return delays

from __future__ import annotations

import glob
from pathlib import Path

from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker

from .visualization import save_schaefer_sanity_plot


def run_schaefer_parcellation_sanity_check(
    derivatives_dir: str | Path = "narratives/derivatives/afni-nosmooth",
    output_path: str | Path = "outputs/figures/schaefer_sanity_check.png",
    n_rois: int = 400,
) -> tuple[str, tuple[int, int]]:
    """
    Run a small parcellation check on the first downloaded clean BOLD file.

    The diagnostic figure is saved to ``output_path``. Nothing is shown
    interactively.
    """
    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=n_rois,
        yeo_networks=7,
        resolution_mm=2,
    )
    masker = NiftiLabelsMasker(
        labels_img=schaefer_atlas.maps,
        standardize=True,
        memory="nilearn_cache",
    )

    clean_files = sorted(
        glob.glob(
            str(
                Path(derivatives_dir)
                / "sub-*/func/*_desc-clean_bold.nii.gz"
            )
        )
    )
    if not clean_files:
        raise FileNotFoundError(
            f"No downloaded afni-nosmooth files found under {derivatives_dir}."
        )

    sample_file = clean_files[0]
    schaefer_time_series = masker.fit_transform(sample_file)
    save_schaefer_sanity_plot(
        schaefer_atlas.maps,
        schaefer_atlas.labels,
        schaefer_time_series,
        output_path,
    )
    return sample_file, schaefer_time_series.shape

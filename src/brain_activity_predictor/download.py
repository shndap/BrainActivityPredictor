from __future__ import annotations

import glob
import subprocess
from pathlib import Path


def run_command(command: list[str], cwd: str | Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def configure_git_identity(
    name: str = "Brain Activity Predictor",
    email: str = "brain-activity@example.invalid",
) -> None:
    run_command(["git", "config", "--global", "user.name", name])
    run_command(["git", "config", "--global", "user.email", email])


def clone_narratives(
    output_dir: str | Path = "narratives",
    source_url: str = "https://datasets.datalad.org/labs/hasson/narratives",
) -> Path:
    output_dir = Path(output_dir)
    if output_dir.exists():
        return output_dir
    run_command(["datalad", "clone", source_url, str(output_dir)])
    return output_dir


def install_afni_nosmooth(narratives_dir: str | Path = "narratives") -> None:
    run_command(
        ["datalad", "install", "-r", "derivatives/afni-nosmooth"],
        cwd=narratives_dir,
    )


def fetch_subject_files(
    narratives_dir: str | Path = "narratives",
    max_subjects: int = 25,
) -> None:
    narratives_dir = Path(narratives_dir)
    all_subjects = sorted(glob.glob(str(narratives_dir / "derivatives/afni-nosmooth/sub-*")))
    subjects = all_subjects[:max_subjects]
    print(f"Found {len(subjects)} subjects targeted for download.")

    for index, subject_dir in enumerate(subjects, 1):
        subject_dir = Path(subject_dir)
        bold_pattern = str(subject_dir / "func/*_desc-clean_bold.nii.gz")
        events_pattern = str(subject_dir / "func/*_events.tsv").replace(
            "/derivatives/afni-nosmooth/",
            "/",
        )

        target_files = glob.glob(bold_pattern) + glob.glob(events_pattern)
        files_to_get = [
            path
            for path in target_files
            if not (Path(path).exists() and Path(path).stat().st_size > 0)
        ]

        if not files_to_get:
            print(f"[{index}/{max_subjects}] All files already present for {subject_dir}.")
            continue

        files_for_command = []
        for file_path in files_to_get:
            path = Path(file_path)
            try:
                files_for_command.append(str(path.relative_to(narratives_dir)))
            except ValueError:
                files_for_command.append(str(path))

        print(f"[{index}/{max_subjects}] Fetching {len(files_to_get)} files for {subject_dir}.")
        run_command(["datalad", "get", *files_for_command], cwd=narratives_dir)

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import pandas as pd


def extract_paths(
    derivatives_dir: str | Path,
    raw_dataset_base: str | Path,
    max_subject: int | None = 25,
) -> list[dict[str, Any]]:
    derivatives_dir = Path(derivatives_dir)
    raw_dataset_base = Path(raw_dataset_base)
    clean_files = sorted(
        glob.glob(
            str(
                derivatives_dir
                / "sub-*/func/*_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz"
            )
        )
    )
    matched_units: list[dict[str, Any]] = []

    for clean_file in clean_files:
        clean_file = Path(clean_file)
        filename = clean_file.name
        parts = filename.split("_")
        sub = parts[0]

        if max_subject is not None and int(sub.split("-")[-1]) > max_subject:
            continue

        task_part = [part for part in parts if part.startswith("task-")][0]
        task = task_part.split("-")[1]

        run_parts = [part for part in parts if part.startswith("run-")]
        if run_parts:
            run_id = run_parts[0].split("-")[1]
            run_suffix = f"_{run_parts[0]}"
        else:
            run_id = "1"
            run_suffix = ""

        main_func_dir = raw_dataset_base / sub / "func"
        events_path = main_func_dir / f"{sub}_task-{task}{run_suffix}_events.tsv"
        meta_path = main_func_dir / f"{sub}_task-{task}{run_suffix}_bold.json"

        if events_path.exists() and meta_path.exists():
            try:
                with meta_path.open("rb") as file:
                    tr = json.load(file)["RepetitionTime"]

                events_df = pd.read_csv(events_path, sep="\t")
                run_index = int(run_id) - 1
                if events_df["trial_type"].iloc[run_index] != "story":
                    continue

                audio_name = events_df["stim_file"].iloc[run_index].replace(".wav", "")
                matched_units.append(
                    {
                        "sub": sub,
                        "task": task,
                        "run": run_id,
                        "tr": tr,
                        "clean_file": str(clean_file),
                        "events_file": str(events_path),
                        "transcript_name": audio_name,
                    }
                )
            except Exception as exc:
                print(f"Could not parse metadata for {filename}: {exc}")
        else:
            print(f"Match failed for {sub} | task={task} | run={run_id}")
            print(
                f"  Events: {events_path} -> "
                f"{'FOUND' if events_path.exists() else 'MISSING'}"
            )

    return matched_units

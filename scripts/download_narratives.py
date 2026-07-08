#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_activity_predictor.download import (  # noqa: E402
    clone_narratives,
    configure_git_identity,
    fetch_subject_files,
    install_afni_nosmooth,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Narratives AFNI data.")
    parser.add_argument("--output-dir", default="narratives")
    parser.add_argument("--max-subjects", type=int, default=25)
    parser.add_argument("--git-name", default="Brain Activity Predictor")
    parser.add_argument("--git-email", default="brain-activity@example.invalid")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_git_identity(args.git_name, args.git_email)
    clone_narratives(args.output_dir)
    install_afni_nosmooth(args.output_dir)
    fetch_subject_files(args.output_dir, max_subjects=args.max_subjects)


if __name__ == "__main__":
    main()

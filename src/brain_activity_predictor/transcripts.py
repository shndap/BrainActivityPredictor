from __future__ import annotations

import glob
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io_utils import ensure_dir, save_pickle


def transcripts_to_csv(
    transcripts_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[Path]:
    transcripts_dir = Path(transcripts_dir)
    output_dir = Path(output_dir) if output_dir else transcripts_dir.parent / "csvs"
    ensure_dir(output_dir)

    written_files: list[Path] = []
    for json_path in sorted(transcripts_dir.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as file:
            transcript_json = json.load(file)

        rows: list[dict[str, Any]] = []
        segments = transcript_json["transcript"]
        for index, segment in enumerate(segments):
            current_words = segment["words"]
            rows.extend(current_words)

            start = current_words[-1]["end"]
            if index + 1 == len(segments):
                end = start + 0.01
            else:
                end = segments[index + 1]["words"][-1]["end"]

            rows.append(
                {
                    "word": "<eos>",
                    "start": start,
                    "end": end,
                    "probability": 1.0,
                }
            )

        frame = pd.DataFrame(rows)
        frame.word = (
            frame.word.astype(str)
            .str.replace(r"[^\w\s\<\>^']", "", regex=True)
            .str.strip()
            .str.lower()
        )

        output_path = output_dir / json_path.with_suffix(".csv").name
        frame.sort_values("start").to_csv(output_path, index=False)
        written_files.append(output_path)

    return written_files


def get_transcript_df(audio_features: dict[str, Any], name: str) -> pd.DataFrame:
    filtered_data = {
        key: audio_features[name][key]
        for key in ["words", "start_times", "end_times"]
    }
    return pd.DataFrame(filtered_data).rename(
        columns={
            "words": "word",
            "start_times": "start",
            "end_times": "end",
        }
    )


def get_transcript_full_df(audio_features: dict[str, Any], name: str) -> pd.DataFrame:
    embeddings = audio_features[name]["embeddings"]
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()

    return pd.concat(
        [
            get_transcript_df(audio_features, name),
            pd.DataFrame(
                {
                    "embeddings": [np.array(vector) for vector in embeddings]
                }
            ),
        ],
        axis=1,
    )


def extract_embeddings_from_dir(
    transcripts_dir: str | Path,
    output_filename: str | Path = "story_embeddings.pkl",
    model_name: str = "gpt2",
    target_layer: int = 8,
) -> dict[str, dict[str, Any]]:
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    warnings.filterwarnings(
        "ignore",
        message=".*Token indices sequence length is longer.*",
    )

    csv_files = glob.glob(str(Path(transcripts_dir) / "*.csv"))
    if not csv_files:
        print(f"No CSV files found in directory: {transcripts_dir}")
        return {}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_name} onto {device}.")
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    extracted_stories: dict[str, dict[str, Any]] = {}

    for file_path in tqdm(csv_files, desc="Processing transcript files"):
        story_name = Path(file_path).stem

        try:
            transcript_df = pd.read_csv(file_path)
            if "word" not in transcript_df.columns:
                print(f"Skipping {file_path}: missing 'word' column.")
                continue

            transcript_df["word"] = transcript_df["word"].astype(str).str.strip()
            transcript_df = transcript_df.dropna(subset=["word"])
            transcript_df = transcript_df[transcript_df["word"] != ""]
            words_list = transcript_df["word"].tolist()

            if not words_list:
                continue

            encoded = tokenizer(
                words_list,
                is_split_into_words=True,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"]
            word_ids = encoded.word_ids()

            total_tokens = len(input_ids)
            token_embeddings = np.zeros((total_tokens, model.config.hidden_size))
            token_counts = np.zeros(total_tokens)

            max_len = 512
            stride = 256
            for start in range(0, total_tokens, stride):
                end = min(start + max_len, total_tokens)
                window_ids = input_ids[start:end]
                if not window_ids:
                    continue

                with torch.no_grad():
                    outputs = model(
                        torch.tensor([window_ids]).to(device),
                        output_hidden_states=True,
                    )
                    window_hidden = (
                        outputs.hidden_states[target_layer].squeeze(0).cpu().numpy()
                    )

                for pos, global_pos in enumerate(range(start, end)):
                    token_embeddings[global_pos] += window_hidden[pos]
                    token_counts[global_pos] += 1

            token_embeddings /= np.maximum(token_counts, 1)[:, np.newaxis]
            token_embeddings -= np.mean(token_embeddings, axis=0)

            word_embeddings = []
            word_ids_arr = np.array(word_ids)
            for index in range(len(words_list)):
                token_indices = np.where(word_ids_arr == index)[0]
                if len(token_indices) > 0:
                    word_vec = np.mean(token_embeddings[token_indices], axis=0)
                else:
                    word_vec = np.zeros(model.config.hidden_size)
                word_embeddings.append(word_vec)

            extracted_stories[story_name] = {
                "words": words_list,
                "start_times": (
                    transcript_df["start"].tolist()
                    if "start" in transcript_df.columns
                    else []
                ),
                "end_times": (
                    transcript_df["end"].tolist()
                    if "end" in transcript_df.columns
                    else []
                ),
                "embeddings": np.stack(word_embeddings),
            }

        except Exception as exc:
            print(f"Error processing file {file_path}: {exc}")
            continue

    print(f"Writing features to: {output_filename}")
    save_pickle(extracted_stories, output_filename)
    return extracted_stories

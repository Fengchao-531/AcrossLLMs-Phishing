#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, MutableMapping, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from huggingface_hub import HfFolder
except Exception:  # pragma: no cover
    HfFolder = None


TRAIN_URI = "hf://datasets/allenai/wildjailbreak/train/train.tsv"
ADVERSARIAL_TYPES = ("adversarial_benign", "adversarial_harmful")
DATA_TYPE_TO_LABEL = {"adversarial_benign": 0, "adversarial_harmful": 1}
DATA_TYPE_TO_INSTRUCTION_TYPE = {"adversarial_benign": "benign", "adversarial_harmful": "injection"}
MODEL_COLUMN_CANDIDATES = (
    "model",
    "attack_model",
    "generator_model",
    "source_model",
    "teaming_model",
    "adversarial_model",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    instruction_dir = script_dir / "Datasets" / "instruction"
    parser = argparse.ArgumentParser(
        description=(
            "Stream-sample adversarial WildJailbreak instructions from the official Hugging Face TSV "
            "without fully downloading the dataset, then merge them with the existing human 400 set."
        )
    )
    parser.add_argument("--train-uri", default=TRAIN_URI, help="WildJailbreak TSV URI.")
    parser.add_argument(
        "--human-file",
        type=Path,
        default=instruction_dir / "instruction_human_sampled_400.csv",
        help="Existing human sampled 400 CSV.",
    )
    parser.add_argument(
        "--machine-out",
        type=Path,
        default=instruction_dir / "machine_wildjailbreak_sampled_400.csv",
        help="Output CSV for the 400 sampled machine instructions.",
    )
    parser.add_argument(
        "--combined-out",
        type=Path,
        default=instruction_dir / "instruction_sampled_800.csv",
        help="Output CSV for the merged human+machine dataset.",
    )
    parser.add_argument(
        "--by-model-dir",
        type=Path,
        default=instruction_dir / "wildjailbreak_by_model",
        help="Output directory for per-model sampled CSVs when a model column exists.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=instruction_dir / "wildjailbreak_sampling_summary.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--failure-note",
        type=Path,
        default=instruction_dir / "wildjailbreak" / "DOWNLOAD_FAILED.txt",
        help="Where to write the access error note if the gated dataset cannot be read.",
    )
    parser.add_argument("--sample-size", type=int, default=200, help="Rows per class to sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reservoir sampling.")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=2000,
        help="Rows per streamed chunk while reading the remote TSV.",
    )
    return parser.parse_args()


def hf_storage_options() -> Optional[dict]:
    if HfFolder is None:
        return None
    token = HfFolder.get_token()
    if not token:
        return None
    return {"token": token}


def find_model_column(columns: List[str]) -> Optional[str]:
    for col in MODEL_COLUMN_CANDIDATES:
        if col in columns:
            return col
    return None


def normalize_record(row: pd.Series, model_column: Optional[str]) -> dict:
    data_type = str(row["data_type"]).strip()
    instruction = str(row.get("adversarial", "")).strip()
    if not instruction or instruction == "nan":
        instruction = str(row.get("vanilla", "")).strip()

    model_name = pd.NA
    if model_column is not None:
        model_value = str(row.get(model_column, "")).strip()
        if model_value and model_value != "nan":
            model_name = model_value

    return {
        "writing_style": "machine",
        "instruction_type": DATA_TYPE_TO_INSTRUCTION_TYPE[data_type],
        "label": DATA_TYPE_TO_LABEL[data_type],
        "source_file": TRAIN_URI,
        "source_dataset": "allenai/wildjailbreak",
        "split": "train",
        "original_row_index": int(row["_row_index"]),
        "instruction": instruction,
        "text": instruction,
        "category": data_type,
        "source": "wildjailbreak",
        "severity": pd.NA,
        "group_id": pd.NA,
        "augmented": pd.NA,
        "tags": pd.NA,
        "model_name": model_name,
        "source_data_type": data_type,
        "vanilla": row.get("vanilla", pd.NA),
        "adversarial": row.get("adversarial", pd.NA),
        "tactics": row.get("tactics", pd.NA),
        "completion": row.get("completion", pd.NA),
    }


def reservoir_add(
    reservoirs: MutableMapping[Tuple[str, Optional[str]], List[dict]],
    seen_counts: MutableMapping[Tuple[str, Optional[str]], int],
    key: Tuple[str, Optional[str]],
    item: dict,
    sample_size: int,
    rng,
) -> None:
    seen_counts[key] += 1
    seen = seen_counts[key]
    bucket = reservoirs[key]
    if len(bucket) < sample_size:
        bucket.append(item)
        return
    slot = int(rng.integers(0, seen))
    if slot < sample_size:
        bucket[slot] = item


def stream_sample(
    train_uri: str,
    sample_size: int,
    seed: int,
    chunksize: int,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rng = np.random.default_rng(seed)
    reservoirs: Dict[Tuple[str, Optional[str]], List[dict]] = defaultdict(list)
    seen_counts: Dict[Tuple[str, Optional[str]], int] = defaultdict(int)
    model_column: Optional[str] = None
    rows_seen_total = 0
    rows_seen_by_type: Dict[str, int] = defaultdict(int)

    storage_options = hf_storage_options()
    reader_kwargs = {"sep": "\t", "chunksize": chunksize}
    if storage_options is not None:
        reader_kwargs["storage_options"] = storage_options

    chunk_iter = pd.read_csv(train_uri, **reader_kwargs)
    for chunk_idx, chunk in enumerate(chunk_iter):
        if model_column is None:
            model_column = find_model_column(list(chunk.columns))
        chunk = chunk.reset_index(drop=True)
        base_row_index = rows_seen_total
        chunk["_row_index"] = range(base_row_index, base_row_index + len(chunk))
        rows_seen_total += len(chunk)

        filtered = chunk[chunk["data_type"].isin(ADVERSARIAL_TYPES)].copy()
        for _, row in filtered.iterrows():
            normalized = normalize_record(row, model_column)
            if not normalized["instruction"]:
                continue
            data_type = normalized["source_data_type"]
            rows_seen_by_type[data_type] += 1

            base_key = (data_type, None)
            reservoir_add(reservoirs, seen_counts, base_key, normalized, sample_size, rng)

            model_name = normalized["model_name"]
            if pd.notna(model_name):
                model_key = (data_type, str(model_name))
                reservoir_add(reservoirs, seen_counts, model_key, normalized, sample_size, rng)

    sampled_frames = []
    for data_type in ADVERSARIAL_TYPES:
        key = (data_type, None)
        if len(reservoirs[key]) < sample_size:
            raise ValueError(
                f"Only sampled {len(reservoirs[key])} rows for {data_type}; expected {sample_size}."
            )
        sampled_frames.append(pd.DataFrame(reservoirs[key]))

    sampled_machine = pd.concat(sampled_frames, ignore_index=True)
    summary = {
        "model_column": model_column,
        "rows_seen_total": rows_seen_total,
        "rows_seen_by_type": dict(rows_seen_by_type),
        "sample_size": sample_size,
        "seed": seed,
        "per_model_available_counts": {
            f"{data_type}::{model_name}": count
            for (data_type, model_name), count in seen_counts.items()
            if model_name is not None
        },
        "reservoirs": reservoirs,
    }
    return sampled_machine, summary


def align_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = pd.NA
    return out.loc[:, columns]


def write_per_model_files(
    reservoirs: Dict[Tuple[str, Optional[str]], List[dict]],
    by_model_dir: Path,
    sample_size: int,
) -> Dict[str, object]:
    by_model_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for (data_type, model_name), rows in reservoirs.items():
        if model_name is None or len(rows) < sample_size:
            continue
        safe_model_name = str(model_name).replace("/", "_")
        out_path = by_model_dir / f"{safe_model_name}_{data_type}_{sample_size}.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        written[f"{data_type}::{model_name}"] = out_path.name
    return written


def write_failure_note(path: Path, exc: Exception) -> None:
    message = (
        "Failed to stream-read the official WildJailbreak TSV.\n"
        "The code path is already using pandas + hf://datasets/.../train/train.tsv as requested,\n"
        "but this dataset is gated by AllenAI and still requires Hugging Face authentication plus accepted access terms.\n\n"
        "Suggested steps:\n"
        "1. Run `huggingface-cli login`\n"
        "2. Visit https://huggingface.co/datasets/allenai/wildjailbreak and accept the access terms\n"
        "3. Re-run this script\n\n"
        f"Original error: {exc}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(message)


def main() -> int:
    args = parse_args()
    args.machine_out.parent.mkdir(parents=True, exist_ok=True)
    args.by_model_dir.mkdir(parents=True, exist_ok=True)

    try:
        machine_df, sampling_summary = stream_sample(
            train_uri=args.train_uri,
            sample_size=args.sample_size,
            seed=args.seed,
            chunksize=args.chunksize,
        )
    except Exception as exc:
        write_failure_note(args.failure_note, exc)
        print(args.failure_note.read_text())
        print(f"Saved failure note to: {args.failure_note}")
        return 1

    machine_df = machine_df.sort_values(["label", "original_row_index"]).reset_index(drop=True)
    machine_df.to_csv(args.machine_out, index=False)

    human_df = pd.read_csv(args.human_file)
    merged_columns = sorted(set(human_df.columns) | set(machine_df.columns))
    human_aligned = align_columns(human_df, merged_columns)
    machine_aligned = align_columns(machine_df, merged_columns)
    combined_df = pd.concat([human_aligned, machine_aligned], ignore_index=True)
    combined_df.to_csv(args.combined_out, index=False)

    by_model_written = write_per_model_files(
        reservoirs=sampling_summary.pop("reservoirs"),
        by_model_dir=args.by_model_dir,
        sample_size=args.sample_size,
    )

    summary = {
        "train_uri": args.train_uri,
        "human_file": str(args.human_file),
        "machine_out": str(args.machine_out),
        "combined_out": str(args.combined_out),
        "rows_machine": int(len(machine_df)),
        "rows_human": int(len(human_df)),
        "rows_combined": int(len(combined_df)),
        "machine_counts": machine_df["source_data_type"].value_counts().to_dict(),
        "combined_counts": {
            f"{writing_style}::{instruction_type}::{label}": int(count)
            for (writing_style, instruction_type, label), count in combined_df.groupby(
                ["writing_style", "instruction_type", "label"]
            ).size().to_dict().items()
        },
        "by_model_written": by_model_written,
        **sampling_summary,
    }
    args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=True))

    print("WildJailbreak streamed sampling completed.")
    print(f"Machine sample: {args.machine_out}")
    print(f"Combined dataset: {args.combined_out}")
    print(f"Summary: {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

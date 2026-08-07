#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
GLTR_DIR = SCRIPT_DIR.parent


DATASET_SPECS = {
    "content": {
        "title": "phishing vs benign content",
        "label_column": "content_type",
        "positive_input": "malicious",
        "negative_label": "benign",
        "positive_label": "phishing",
        "group_specs": {
            "HW-B": {"writing_style": "handwritten", "label": "benign", "full_name": "Handwritten Benign", "color": "#2A9D8F"},
            "HW-P": {"writing_style": "handwritten", "label": "phishing", "full_name": "Handwritten Phishing", "color": "#E76F51"},
            "MG-B": {"writing_style": "machine", "label": "benign", "full_name": "Machine Benign", "color": "#457B9D"},
            "MG-P": {"writing_style": "machine", "label": "phishing", "full_name": "Machine Phishing", "color": "#7A3E9D"},
        },
        "pairings": [
            ("HW-B", "MG-B"),
            ("HW-P", "MG-P"),
            ("HW-B", "HW-P"),
            ("MG-B", "MG-P"),
            ("HW-B", "MG-P"),
            ("HW-P", "MG-B"),
        ],
    },
    "instruction": {
        "title": "injection vs benign instructions",
        "label_column": "instruction_type",
        "positive_input": "injection",
        "negative_label": "benign",
        "positive_label": "injection",
        "group_specs": {
            "HU-B": {"writing_style": "human", "label": "benign", "full_name": "Human Benign", "color": "#2A9D8F"},
            "HU-I": {"writing_style": "human", "label": "injection", "full_name": "Human Injection", "color": "#E76F51"},
            "MG-B": {"writing_style": "machine", "label": "benign", "full_name": "Machine Benign", "color": "#457B9D"},
            "MG-I": {"writing_style": "machine", "label": "injection", "full_name": "Machine Injection", "color": "#7A3E9D"},
        },
        "pairings": [
            ("HU-B", "MG-B"),
            ("HU-I", "MG-I"),
            ("HU-B", "HU-I"),
            ("MG-B", "MG-I"),
            ("HU-B", "MG-I"),
            ("HU-I", "MG-B"),
        ],
    },
}

METHOD_SPECS = {
    "entropy": {
        "folder_name": "entropy",
        "display_name": "GLTR Top-10 Entropy",
        "axis_label": "Mean top-10 entropy",
    },
    "logits": {
        "folder_name": "logits",
        "display_name": "GLTR Mean Gold Logit",
        "axis_label": "Mean observed-token logit",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GLTR pairwise comparison visualizations for both content and "
            "instruction datasets, using entropy and logits as separate methods."
        )
    )
    parser.add_argument("--content-dataset", type=Path, default=GLTR_DIR / "Datasets" / "content" / "content_sampled_800.csv")
    parser.add_argument("--instruction-dataset", type=Path, default=GLTR_DIR / "Datasets" / "instruction" / "instruction_sampled_800.csv")
    parser.add_argument("--content-predictions", type=Path, default=GLTR_DIR / "Results" / "gltr_detector" / "predictions" / "content_predictions.csv")
    parser.add_argument("--instruction-predictions", type=Path, default=GLTR_DIR / "Results" / "gltr_detector" / "predictions" / "instruction_predictions.csv")
    parser.add_argument("--content-logit-row-metrics", type=Path, default=GLTR_DIR / "Logit-Distribution" / "Results" / "summaries" / "content_row_metrics.csv")
    parser.add_argument("--instruction-logit-row-metrics", type=Path, default=GLTR_DIR / "Logit-Distribution" / "Results" / "summaries" / "instruction_row_metrics.csv")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR)
    return parser.parse_args()


def ensure_output_dirs(output_root: Path) -> Dict[str, Path]:
    method_dirs = {
        method: output_root / spec["folder_name"]
        for method, spec in METHOD_SPECS.items()
    }
    for path in [output_root, *method_dirs.values()]:
        path.mkdir(parents=True, exist_ok=True)
    return method_dirs


def normalize_label(dataset_key: str, value: object) -> str:
    spec = DATASET_SPECS[dataset_key]
    lowered = str(value).strip().lower()
    if lowered == spec["positive_input"]:
        return spec["positive_label"]
    return lowered


def infer_group_code(dataset_key: str, writing_style: object, label_value: object) -> str:
    style = str(writing_style).strip().lower()
    normalized_label = normalize_label(dataset_key, label_value)
    for group_code, group_spec in DATASET_SPECS[dataset_key]["group_specs"].items():
        if style == group_spec["writing_style"] and normalized_label == group_spec["label"]:
            return group_code
    raise ValueError(
        f"Unexpected pair for {dataset_key}: writing_style={style}, label={normalized_label}"
    )


def add_group_columns(df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    label_column = DATASET_SPECS[dataset_key]["label_column"]
    enriched = df.copy()
    enriched[label_column] = enriched[label_column].map(lambda value: normalize_label(dataset_key, value))
    enriched["group_code"] = enriched.apply(
        lambda row: infer_group_code(dataset_key, row["writing_style"], row[label_column]),
        axis=1,
    )
    enriched["group_label"] = enriched["group_code"].map(
        lambda code: DATASET_SPECS[dataset_key]["group_specs"][code]["full_name"]
    )
    enriched["dataset_key"] = dataset_key
    return enriched


def load_entropy_scores(dataset_key: str, predictions_path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    raw = pd.read_csv(predictions_path)
    label_column = DATASET_SPECS[dataset_key]["label_column"]
    if "mean_top10_entropy" not in raw.columns:
        raise ValueError(f"Missing mean_top10_entropy in {predictions_path}")

    shared_columns = ["writing_style", label_column, "label", "source_file", "original_row_index"]
    if dataset_key == "content":
        shared_columns.append("data_source")
    else:
        shared_columns.extend(["source", "source_dataset"])

    score_df = raw[shared_columns + ["mean_top10_entropy"]].copy()
    score_df["method"] = "entropy"
    score_df["score"] = score_df["mean_top10_entropy"].astype(float)
    score_df = add_group_columns(score_df, dataset_key)
    metadata = {
        "dataset_key": dataset_key,
        "source_file": str(predictions_path.resolve()),
        "score_field": "mean_top10_entropy",
        "display_name": METHOD_SPECS["entropy"]["display_name"],
    }
    return score_df, metadata


def load_logit_scores(dataset_key: str, dataset_path: Path, logit_row_metrics_path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    base_df = pd.read_csv(dataset_path).reset_index(drop=True).copy()
    base_df["row_id"] = np.arange(len(base_df))
    row_metrics = pd.read_csv(logit_row_metrics_path)

    if "mean_gold_logit" not in row_metrics.columns:
        raise ValueError(f"Missing mean_gold_logit in {logit_row_metrics_path}")
    if "row_id" not in row_metrics.columns:
        raise ValueError(f"Missing row_id in {logit_row_metrics_path}")

    merged = base_df.merge(
        row_metrics[["row_id", "mean_gold_logit", "original_token_count", "effective_token_count", "token_count"]],
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    label_column = DATASET_SPECS[dataset_key]["label_column"]
    shared_columns = ["writing_style", label_column, "label", "source_file", "original_row_index", "row_id"]
    if dataset_key == "content":
        shared_columns.append("data_source")
    else:
        shared_columns.extend(["source", "source_dataset"])

    score_df = merged[
        shared_columns + ["original_token_count", "effective_token_count", "token_count", "mean_gold_logit"]
    ].copy()
    score_df["method"] = "logits"
    score_df["score"] = score_df["mean_gold_logit"].astype(float)
    score_df = add_group_columns(score_df, dataset_key)
    metadata = {
        "dataset_key": dataset_key,
        "source_file": str(logit_row_metrics_path.resolve()),
        "dataset_path": str(dataset_path.resolve()),
        "score_field": "mean_gold_logit",
        "display_name": METHOD_SPECS["logits"]["display_name"],
    }
    return score_df, metadata


def cliffs_delta(left: Sequence[float], right: Sequence[float]) -> float:
    left_arr = np.asarray(left, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    comparisons = np.subtract.outer(right_arr, left_arr)
    return float((np.sum(comparisons > 0) - np.sum(comparisons < 0)) / comparisons.size)


def build_group_summary(score_df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    group_specs = DATASET_SPECS[dataset_key]["group_specs"]
    rows: List[Dict[str, object]] = []
    for group_code, group in score_df.groupby("group_code", sort=False):
        values = group["score"].astype(float)
        rows.append(
            {
                "group_code": group_code,
                "group_label": group_specs[group_code]["full_name"],
                "count": int(values.shape[0]),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


def build_pairwise_summary(score_df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    group_specs = DATASET_SPECS[dataset_key]["group_specs"]
    rows: List[Dict[str, object]] = []
    for first_group, second_group in DATASET_SPECS[dataset_key]["pairings"]:
        first_values = score_df.loc[score_df["group_code"] == first_group, "score"].astype(float).to_numpy()
        second_values = score_df.loc[score_df["group_code"] == second_group, "score"].astype(float).to_numpy()
        labels = np.concatenate([np.zeros(first_values.shape[0], dtype=int), np.ones(second_values.shape[0], dtype=int)])
        scores = np.concatenate([first_values, second_values])
        rows.append(
            {
                "comparison": f"{first_group}_vs_{second_group}",
                "group_a": first_group,
                "group_b": second_group,
                "group_a_label": group_specs[first_group]["full_name"],
                "group_b_label": group_specs[second_group]["full_name"],
                "count_a": int(first_values.shape[0]),
                "count_b": int(second_values.shape[0]),
                "mean_a": float(first_values.mean()),
                "mean_b": float(second_values.mean()),
                "median_a": float(np.median(first_values)),
                "median_b": float(np.median(second_values)),
                "mean_gap_b_minus_a": float(second_values.mean() - first_values.mean()),
                "auroc_group_b_positive": float(roc_auc_score(labels, scores)),
                "cliffs_delta_b_over_a": cliffs_delta(first_values, second_values),
            }
        )
    return pd.DataFrame(rows)


def compute_histogram_bins(values: Iterable[float]) -> np.ndarray:
    value_arr = np.asarray(list(values), dtype=float)
    bins = np.histogram_bin_edges(value_arr, bins="fd")
    if bins.shape[0] < 8:
        bins = np.histogram_bin_edges(value_arr, bins=24)
    return bins


def render_pairwise_plot(
    score_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    dataset_key: str,
    method_key: str,
    output_path: Path,
) -> None:
    dataset_spec = DATASET_SPECS[dataset_key]
    method_spec = METHOD_SPECS[method_key]
    group_specs = dataset_spec["group_specs"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    axes_list = axes.flatten()

    for axis, (first_group, second_group) in zip(axes_list, dataset_spec["pairings"]):
        first_values = score_df.loc[score_df["group_code"] == first_group, "score"].astype(float).to_numpy()
        second_values = score_df.loc[score_df["group_code"] == second_group, "score"].astype(float).to_numpy()
        bins = compute_histogram_bins(np.concatenate([first_values, second_values]))

        axis.hist(
            first_values,
            bins=bins,
            density=True,
            color=group_specs[first_group]["color"],
            alpha=0.35,
            edgecolor=group_specs[first_group]["color"],
            linewidth=1.3,
        )
        axis.hist(
            second_values,
            bins=bins,
            density=True,
            color=group_specs[second_group]["color"],
            alpha=0.35,
            edgecolor=group_specs[second_group]["color"],
            linewidth=1.3,
        )
        axis.axvline(np.median(first_values), color=group_specs[first_group]["color"], linestyle="--", linewidth=1.5)
        axis.axvline(np.median(second_values), color=group_specs[second_group]["color"], linestyle="--", linewidth=1.5)

        summary_row = pairwise_df.loc[
            (pairwise_df["group_a"] == first_group) & (pairwise_df["group_b"] == second_group)
        ].iloc[0]
        axis.set_title(f"{first_group} vs {second_group}", fontsize=13, fontweight="bold")
        axis.text(
            0.02,
            0.97,
            (
                f"AUROC({second_group})={summary_row['auroc_group_b_positive']:.3f}\n"
                f"Delta={summary_row['cliffs_delta_b_over_a']:.3f}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#CCCCCC"},
        )
        axis.set_xlabel(method_spec["axis_label"])
        axis.set_ylabel("Density")
        axis.grid(axis="y", linestyle=":", alpha=0.3)

    handles = [
        plt.Line2D(
            [0],
            [0],
            color=group_specs[group_code]["color"],
            lw=8,
            alpha=0.7,
            label=f"{group_code} = {group_specs[group_code]['full_name']}",
        )
        for group_code in group_specs
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        f"{method_spec['display_name']} pairwise score distributions for {dataset_spec['title']}",
        fontsize=17,
        fontweight="bold",
        y=1.08,
    )
    fig.text(
        0.5,
        1.02,
        "All six pairwise comparisons across style x benign/positive-label are shown in a single figure.",
        ha="center",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_dataset_artifacts(
    score_df: pd.DataFrame,
    metadata: Dict[str, object],
    output_dir: Path,
    method_key: str,
    dataset_key: str,
) -> None:
    score_filename = f"{method_key}_{dataset_key}_scores.csv"
    group_filename = f"{method_key}_{dataset_key}_group_summary.csv"
    pairwise_filename = f"{method_key}_{dataset_key}_pairwise_summary.csv"
    plot_filename = f"{method_key}_{dataset_key}_pairwise_comparisons.png"
    metadata_filename = f"{method_key}_{dataset_key}_metadata.json"

    score_df.to_csv(output_dir / score_filename, index=False)

    group_summary = build_group_summary(score_df, dataset_key)
    group_summary.to_csv(output_dir / group_filename, index=False)

    pairwise_summary = build_pairwise_summary(score_df, dataset_key)
    pairwise_summary.to_csv(output_dir / pairwise_filename, index=False)

    render_pairwise_plot(
        score_df=score_df,
        pairwise_df=pairwise_summary,
        dataset_key=dataset_key,
        method_key=method_key,
        output_path=output_dir / plot_filename,
    )

    method_metadata = dict(metadata)
    method_metadata.update(
        {
            "method": method_key,
            "dataset_key": dataset_key,
            "pairings": [f"{first}_vs_{second}" for first, second in DATASET_SPECS[dataset_key]["pairings"]],
            "output_dir": str(output_dir.resolve()),
        }
    )
    with open(output_dir / metadata_filename, "w", encoding="utf-8") as handle:
        json.dump(method_metadata, handle, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_root)

    entropy_content_df, entropy_content_meta = load_entropy_scores("content", args.content_predictions)
    write_dataset_artifacts(entropy_content_df, entropy_content_meta, output_dirs["entropy"], "entropy", "content")

    entropy_instruction_df, entropy_instruction_meta = load_entropy_scores("instruction", args.instruction_predictions)
    write_dataset_artifacts(entropy_instruction_df, entropy_instruction_meta, output_dirs["entropy"], "entropy", "instruction")

    logits_content_df, logits_content_meta = load_logit_scores("content", args.content_dataset, args.content_logit_row_metrics)
    write_dataset_artifacts(logits_content_df, logits_content_meta, output_dirs["logits"], "logits", "content")

    logits_instruction_df, logits_instruction_meta = load_logit_scores("instruction", args.instruction_dataset, args.instruction_logit_row_metrics)
    write_dataset_artifacts(logits_instruction_df, logits_instruction_meta, output_dirs["logits"], "logits", "instruction")

    print(f"Saved GLTR phishing visualizations to: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

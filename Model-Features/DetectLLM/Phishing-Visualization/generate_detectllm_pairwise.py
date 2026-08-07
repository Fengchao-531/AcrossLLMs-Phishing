#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
DETECTLLM_DIR = SCRIPT_DIR.parent
if str(DETECTLLM_DIR) not in sys.path:
    sys.path.insert(0, str(DETECTLLM_DIR))

from DetectLLM import CausalLMScorer, DetectLLMFeatureExtractor, T5PerturbationGenerator
from evaluate_detectllm_detector import build_feature_rows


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
    "lrr": {
        "score_column": "score_lrr",
        "folder_name": "LRR",
        "display_name": "DetectLLM-LRR",
        "axis_label": "LRR score",
    },
    "npr": {
        "score_column": "score_npr",
        "folder_name": "NPR",
        "display_name": "DetectLLM-NPR",
        "axis_label": "NPR score",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate DetectLLM pairwise visualizations for both content and "
            "instruction datasets, with separate LRR and NPR output folders."
        )
    )
    parser.add_argument(
        "--content-dataset",
        type=Path,
        default=DETECTLLM_DIR.parent / "GLTR" / "Datasets" / "content" / "content_sampled_800.csv",
        help="Path to the 800-row content dataset.",
    )
    parser.add_argument(
        "--instruction-dataset",
        type=Path,
        default=DETECTLLM_DIR.parent / "GLTR" / "Datasets" / "instruction" / "instruction_sampled_800.csv",
        help="Path to the 800-row instruction dataset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=SCRIPT_DIR,
        help="Root folder that contains the LRR/ and NPR/ output directories.",
    )
    parser.add_argument("--model", default="gpt2", help="Reference causal LM.")
    parser.add_argument("--perturb-model", default="t5-small", help="T5-like perturbation model for NPR.")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument("--n-perturbations", type=int, default=5, help="NPR perturbation count.")
    parser.add_argument("--pct-words-masked", type=float, default=0.3, help="Word masking rate for NPR.")
    parser.add_argument("--span-length", type=int, default=2, help="Word span length for NPR.")
    parser.add_argument("--buffer-size", type=int, default=1, help="Token buffer between masked spans.")
    parser.add_argument("--chunk-size", type=int, default=20, help="Perturbation batch size.")
    parser.add_argument("--mask-top-p", type=float, default=1.0, help="Top-p sampling for T5 perturbations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for perturbation sampling.")
    parser.add_argument("--progress-every", type=int, default=25, help="Print progress every N rows.")
    parser.add_argument(
        "--content-cache-path",
        type=Path,
        default=SCRIPT_DIR / "shared" / "content_detectllm_scores.csv",
        help="Shared CSV cache for full DetectLLM content scores.",
    )
    parser.add_argument(
        "--instruction-cache-path",
        type=Path,
        default=SCRIPT_DIR / "shared" / "instruction_detectllm_scores.csv",
        help="Shared CSV cache for full DetectLLM instruction scores.",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore cached shared scores and recompute from the source datasets.",
    )
    return parser.parse_args()


def ensure_output_dirs(output_root: Path) -> Dict[str, Path]:
    shared_dir = output_root / "shared"
    method_dirs = {
        method: output_root / spec["folder_name"]
        for method, spec in METHOD_SPECS.items()
    }

    for path in [output_root, shared_dir, *method_dirs.values()]:
        path.mkdir(parents=True, exist_ok=True)

    return {"shared": shared_dir, **method_dirs}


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


def has_full_cache(cache_df: pd.DataFrame, dataset_key: str, expected_rows: int = 800) -> bool:
    label_column = DATASET_SPECS[dataset_key]["label_column"]
    required_columns = {"writing_style", label_column, "score_lrr", "score_npr"}
    if not required_columns.issubset(cache_df.columns):
        return False
    if len(cache_df) != expected_rows:
        return False
    if cache_df["score_lrr"].isna().any() or cache_df["score_npr"].isna().any():
        return False
    return True


def compute_full_scores(args: argparse.Namespace, dataset_key: str, dataset_path: Path) -> pd.DataFrame:
    dataset_df = pd.read_csv(dataset_path)
    scorer = CausalLMScorer(model_name_or_path=args.model, device=args.device)
    perturbation_generator = T5PerturbationGenerator(
        model_name_or_path=args.perturb_model,
        device=args.device,
        mask_top_p=args.mask_top_p,
    )
    extractor = DetectLLMFeatureExtractor(
        scorer=scorer,
        perturbation_generator=perturbation_generator,
        n_perturbations=args.n_perturbations,
        pct_words_masked=args.pct_words_masked,
        span_length=args.span_length,
        buffer_size=args.buffer_size,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )

    feature_df = build_feature_rows(
        dataset_df,
        dataset_name=dataset_key,
        extractor=extractor,
        include_npr=True,
        progress_every=args.progress_every,
    )

    merged = dataset_df.reset_index(drop=True).copy()
    for column in feature_df.columns:
        if column in {"dataset_name", "row_id"}:
            continue
        merged[column] = feature_df[column].values
    return merged


def load_or_compute_scores(
    args: argparse.Namespace,
    dataset_key: str,
    dataset_path: Path,
    cache_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    metadata: Dict[str, object] = {
        "dataset_key": dataset_key,
        "dataset_path": str(dataset_path.resolve()),
        "reference_model": args.model,
        "perturbation_model": args.perturb_model,
        "device": args.device,
        "n_perturbations": args.n_perturbations,
        "pct_words_masked": args.pct_words_masked,
        "span_length": args.span_length,
        "buffer_size": args.buffer_size,
        "chunk_size": args.chunk_size,
        "mask_top_p": args.mask_top_p,
        "seed": args.seed,
    }

    if not args.force_recompute and cache_path.exists():
        cached = pd.read_csv(cache_path)
        if has_full_cache(cached, dataset_key):
            metadata["score_source"] = "cache"
            metadata["cache_path"] = str(cache_path.resolve())
            return add_group_columns(cached, dataset_key), metadata

    computed = compute_full_scores(args, dataset_key, dataset_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    computed.to_csv(cache_path, index=False)
    metadata["score_source"] = "recomputed"
    metadata["cache_path"] = str(cache_path.resolve())
    return add_group_columns(computed, dataset_key), metadata


def cliffs_delta(left: Sequence[float], right: Sequence[float]) -> float:
    left_arr = np.asarray(left, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    comparisons = np.subtract.outer(right_arr, left_arr)
    return float((np.sum(comparisons > 0) - np.sum(comparisons < 0)) / comparisons.size)


def build_group_summary(scored_df: pd.DataFrame, dataset_key: str, score_column: str) -> pd.DataFrame:
    group_specs = DATASET_SPECS[dataset_key]["group_specs"]
    rows: List[Dict[str, object]] = []
    for group_code, group_df in scored_df.groupby("group_code", sort=False):
        values = group_df[score_column].astype(float)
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


def build_pairwise_summary(scored_df: pd.DataFrame, dataset_key: str, score_column: str) -> pd.DataFrame:
    group_specs = DATASET_SPECS[dataset_key]["group_specs"]
    pairings = DATASET_SPECS[dataset_key]["pairings"]
    rows: List[Dict[str, object]] = []
    for first_group, second_group in pairings:
        first_values = scored_df.loc[scored_df["group_code"] == first_group, score_column].astype(float).to_numpy()
        second_values = scored_df.loc[scored_df["group_code"] == second_group, score_column].astype(float).to_numpy()
        labels = np.concatenate(
            [np.zeros(first_values.shape[0], dtype=int), np.ones(second_values.shape[0], dtype=int)]
        )
        scores = np.concatenate([first_values, second_values])
        auroc = float(roc_auc_score(labels, scores))
        delta = cliffs_delta(first_values, second_values)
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
                "auroc_group_b_positive": auroc,
                "cliffs_delta_b_over_a": delta,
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
    scored_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    dataset_key: str,
    score_column: str,
    method_key: str,
    output_path: Path,
) -> None:
    dataset_spec = DATASET_SPECS[dataset_key]
    method_spec = METHOD_SPECS[method_key]
    group_specs = dataset_spec["group_specs"]
    pairings = dataset_spec["pairings"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    axes_list = axes.flatten()

    for axis, (first_group, second_group) in zip(axes_list, pairings):
        first_values = scored_df.loc[scored_df["group_code"] == first_group, score_column].astype(float).to_numpy()
        second_values = scored_df.loc[scored_df["group_code"] == second_group, score_column].astype(float).to_numpy()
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
        axis.axvline(
            np.median(second_values),
            color=group_specs[second_group]["color"],
            linestyle="--",
            linewidth=1.5,
        )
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


def build_method_df(scored_df: pd.DataFrame, dataset_key: str, score_column: str, method_key: str) -> pd.DataFrame:
    label_column = DATASET_SPECS[dataset_key]["label_column"]
    base_columns = [
        "writing_style",
        label_column,
        "label",
        "source_file",
        "original_row_index",
        "score_lrr",
        "score_npr",
        "group_code",
        "group_label",
    ]
    optional_columns = [column for column in ["data_source", "source", "source_dataset"] if column in scored_df.columns]
    method_df = scored_df[base_columns + optional_columns].copy()
    method_df["method"] = method_key
    method_df["score"] = method_df[score_column]
    return method_df


def export_method_artifacts(
    scored_df: pd.DataFrame,
    metadata: Dict[str, object],
    output_dir: Path,
    method_key: str,
    dataset_key: str,
) -> None:
    method_spec = METHOD_SPECS[method_key]
    score_column = method_spec["score_column"]

    method_df = build_method_df(scored_df, dataset_key, score_column, method_key)
    method_df.to_csv(output_dir / f"{method_key}_{dataset_key}_scores.csv", index=False)

    group_summary = build_group_summary(scored_df, dataset_key, score_column)
    group_summary.to_csv(output_dir / f"{method_key}_{dataset_key}_group_summary.csv", index=False)

    pairwise_summary = build_pairwise_summary(scored_df, dataset_key, score_column)
    pairwise_summary.to_csv(output_dir / f"{method_key}_{dataset_key}_pairwise_summary.csv", index=False)

    render_pairwise_plot(
        scored_df=scored_df,
        pairwise_df=pairwise_summary,
        dataset_key=dataset_key,
        score_column=score_column,
        method_key=method_key,
        output_path=output_dir / f"{method_key}_{dataset_key}_pairwise_comparisons.png",
    )

    method_metadata = dict(metadata)
    method_metadata.update(
        {
            "method": method_key,
            "score_column": score_column,
            "display_name": method_spec["display_name"],
            "pairings": [f"{first}_vs_{second}" for first, second in DATASET_SPECS[dataset_key]["pairings"]],
            "output_dir": str(output_dir.resolve()),
        }
    )
    with open(output_dir / f"{method_key}_{dataset_key}_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(method_metadata, handle, ensure_ascii=False, indent=2)

    if dataset_key == "content":
        alias_pairs = [
            (f"{method_key}_{dataset_key}_scores.csv", f"{method_key}_content_scores.csv"),
            (f"{method_key}_{dataset_key}_group_summary.csv", f"{method_key}_group_summary.csv"),
            (f"{method_key}_{dataset_key}_pairwise_summary.csv", f"{method_key}_pairwise_summary.csv"),
            (f"{method_key}_{dataset_key}_pairwise_comparisons.png", f"{method_key}_pairwise_comparisons.png"),
            (f"{method_key}_{dataset_key}_metadata.json", f"{method_key}_metadata.json"),
        ]
        for source_name, alias_name in alias_pairs:
            source_path = output_dir / source_name
            alias_path = output_dir / alias_name
            if source_path != alias_path:
                alias_path.write_bytes(source_path.read_bytes())


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_root)

    dataset_payloads = [
        ("content", args.content_dataset, args.content_cache_path),
        ("instruction", args.instruction_dataset, args.instruction_cache_path),
    ]

    for dataset_key, dataset_path, cache_path in dataset_payloads:
        scored_df, metadata = load_or_compute_scores(args, dataset_key, dataset_path, cache_path)
        for method_key in METHOD_SPECS:
            export_method_artifacts(
                scored_df=scored_df,
                metadata=metadata,
                output_dir=output_dirs[method_key],
                method_key=method_key,
                dataset_key=dataset_key,
            )

    print(f"Saved DetectLLM phishing visualizations to: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

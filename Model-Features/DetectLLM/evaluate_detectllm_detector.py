#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from DetectLLM import CausalLMScorer, DetectLLMFeatureExtractor, T5PerturbationGenerator


METHOD_SPECS = {
    "log_likelihood": {
        "column": "score_log_likelihood",
        "label_column": "pred_log_likelihood",
        "threshold_name": "log_likelihood_threshold",
    },
    "log_rank": {
        "column": "score_log_rank",
        "label_column": "pred_log_rank",
        "threshold_name": "log_rank_threshold",
    },
    "lrr": {
        "column": "score_lrr",
        "label_column": "pred_lrr",
        "threshold_name": "lrr_threshold",
    },
    "npr": {
        "column": "score_npr",
        "label_column": "pred_npr",
        "threshold_name": "npr_threshold",
    },
}


def parse_args() -> argparse.Namespace:
    results_dir = SCRIPT_DIR / "Results" / "detectllm_detector"
    shared_dataset_root = SCRIPT_DIR.parent / "GLTR" / "Datasets"
    parser = argparse.ArgumentParser(
        description=(
            "Run DetectLLM feature extraction on the local instruction/content datasets, "
            "save row-level scores, and evaluate zero-shot AUROC/threshold metrics."
        )
    )
    parser.add_argument(
        "--instruction-dataset",
        type=Path,
        default=shared_dataset_root / "instruction" / "instruction_sampled_800.csv",
        help="Path to the 800-row instruction dataset.",
    )
    parser.add_argument(
        "--content-dataset",
        type=Path,
        default=shared_dataset_root / "content" / "content_sampled_800.csv",
        help="Path to the 800-row content dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=results_dir,
        help="Directory for features, predictions, and metrics.",
    )
    parser.add_argument("--model", default="gpt2", help="Reference causal LM.")
    parser.add_argument("--perturb-model", default="t5-small", help="T5-like perturbation model.")
    parser.add_argument("--device", default="auto", help="DetectLLM device: auto/cpu/cuda.")
    parser.add_argument("--n-perturbations", type=int, default=5, help="NPR perturbation count.")
    parser.add_argument("--pct-words-masked", type=float, default=0.3, help="Word masking rate for NPR.")
    parser.add_argument("--span-length", type=int, default=2, help="Word span length for NPR perturbations.")
    parser.add_argument("--buffer-size", type=int, default=1, help="Token buffer between masked spans.")
    parser.add_argument("--chunk-size", type=int, default=20, help="Perturbation batch size.")
    parser.add_argument("--mask-top-p", type=float, default=1.0, help="Top-p sampling for T5 perturbations.")
    parser.add_argument(
        "--skip-npr",
        action="store_true",
        help="Skip NPR if you only want log-likelihood, log-rank, and LRR.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for perturbation sampling.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional cap for quick smoke tests. `0` means use all rows.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress every N rows.",
    )
    return parser.parse_args()


def ensure_output_dirs(base_dir: Path) -> Dict[str, Path]:
    features_dir = base_dir / "features"
    predictions_dir = base_dir / "predictions"
    for path in [base_dir, features_dir, predictions_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {
        "base": base_dir,
        "features": features_dir,
        "predictions": predictions_dir,
    }


def machine_target(value: str) -> int:
    return 1 if str(value).strip().lower() == "machine" else 0


def select_text_column(df: pd.DataFrame, dataset_name: str) -> str:
    if dataset_name == "instruction":
        return "text" if "text" in df.columns else "instruction"
    if dataset_name == "content":
        return "content"
    raise ValueError(f"Unsupported dataset name: {dataset_name}")


def sanitize_score(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return float(value)


def build_feature_rows(
    df: pd.DataFrame,
    dataset_name: str,
    extractor: DetectLLMFeatureExtractor,
    include_npr: bool,
    progress_every: int,
) -> pd.DataFrame:
    text_column = select_text_column(df, dataset_name)
    rows: List[Dict[str, object]] = []
    total = len(df)

    for idx, row in df.reset_index(drop=True).iterrows():
        text = str(row[text_column])
        result = extractor.extract(text, include_npr=include_npr)
        summary = result["summary"]

        feature_row = {
            "dataset_name": dataset_name,
            "row_id": idx,
            "text_column": text_column,
            "target_is_machine": machine_target(row["writing_style"]),
            "writing_style": row["writing_style"],
            "detectllm_reference_model": result["reference_model"],
            "detectllm_perturbation_model": result["perturbation_model"],
            "original_token_count": summary["original_token_count"],
            "effective_token_count": summary["effective_token_count"],
            "was_truncated": summary["was_truncated"],
            "score_log_likelihood": sanitize_score(summary["mean_log_likelihood"]),
            "score_log_rank": sanitize_score(-summary["mean_log_rank"]) if summary["mean_log_rank"] is not None else None,
            "raw_mean_log_rank": sanitize_score(summary["mean_log_rank"]),
            "score_lrr": sanitize_score(summary["lrr"]),
            "score_npr": sanitize_score(summary["npr"]),
            "mean_rank": sanitize_score(summary["mean_rank"]),
            "mean_perturbed_log_rank": sanitize_score(summary["mean_perturbed_log_rank"]),
            "n_perturbations_used": summary["n_perturbations_used"],
        }
        rows.append(feature_row)

        if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == total):
            print(f"[{dataset_name}] extracted DetectLLM scores for {idx + 1}/{total} rows", flush=True)

    return pd.DataFrame(rows)


def best_threshold(y_true: Iterable[int], scores: Iterable[float]) -> float:
    y_list = list(y_true)
    score_list = list(scores)
    fpr, tpr, thresholds = roc_curve(y_list, score_list)
    j_scores = tpr - fpr
    best_idx = int(j_scores.argmax())
    threshold = thresholds[best_idx]
    if math.isinf(threshold):
        return float(max(score_list))
    return float(threshold)


def evaluate_method(y_true: pd.Series, scores: pd.Series) -> Tuple[Dict[str, object], pd.Series]:
    valid_mask = scores.notna()
    y_valid = y_true[valid_mask].astype(int)
    score_valid = scores[valid_mask].astype(float)
    prediction_series = pd.Series(index=scores.index, dtype="Int64")

    if y_valid.empty:
        return {
            "roc_auc": None,
            "threshold": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": None,
            "evaluated_rows": 0,
            "skipped_rows": int((~valid_mask).sum()),
            "note": "No valid scores available for evaluation.",
        }, prediction_series
    if y_valid.nunique() < 2:
        return {
            "roc_auc": None,
            "threshold": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": None,
            "evaluated_rows": int(valid_mask.sum()),
            "skipped_rows": int((~valid_mask).sum()),
            "note": "Need both classes present to compute ROC AUC.",
        }, prediction_series

    threshold = best_threshold(y_valid.tolist(), score_valid.tolist())
    pred_valid = (score_valid >= threshold).astype(int)

    prediction_series.loc[valid_mask] = pred_valid.astype("int64").astype("Int64")

    metrics = {
        "roc_auc": float(roc_auc_score(y_valid, score_valid)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_valid, pred_valid)),
        "precision": float(precision_score(y_valid, pred_valid, zero_division=0)),
        "recall": float(recall_score(y_valid, pred_valid, zero_division=0)),
        "f1": float(f1_score(y_valid, pred_valid, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_valid, pred_valid).tolist(),
        "evaluated_rows": int(valid_mask.sum()),
        "skipped_rows": int((~valid_mask).sum()),
    }
    return metrics, prediction_series


def evaluate_dataset(feature_df: pd.DataFrame, include_npr: bool) -> Tuple[pd.DataFrame, Dict[str, object]]:
    enriched = feature_df.copy()
    y_true = enriched["target_is_machine"].astype(int)

    methods = ["log_likelihood", "log_rank", "lrr"]
    if include_npr:
        methods.append("npr")

    metrics: Dict[str, object] = {
        "rows": int(len(enriched)),
        "machine_rows": int(y_true.sum()),
        "human_rows": int((1 - y_true).sum()),
        "methods": {},
    }

    for method_name in methods:
        spec = METHOD_SPECS[method_name]
        method_metrics, predictions = evaluate_method(y_true, enriched[spec["column"]])
        enriched[spec["label_column"]] = predictions
        enriched[spec["threshold_name"]] = method_metrics["threshold"]
        metrics["methods"][method_name] = method_metrics

    return enriched, metrics


def merge_predictions(original_df: pd.DataFrame, feature_df: pd.DataFrame) -> pd.DataFrame:
    merged = original_df.reset_index(drop=True).copy()
    for column in feature_df.columns:
        if column in {"dataset_name", "row_id"}:
            continue
        merged[column] = feature_df[column].values
    return merged


def maybe_limit_rows(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows and max_rows > 0 and len(df) > max_rows:
        if "writing_style" in df.columns:
            groups = []
            group_count = max(1, df["writing_style"].nunique())
            per_group = max(1, max_rows // group_count)
            for _, group_df in df.groupby("writing_style", sort=False):
                groups.append(group_df.head(per_group))
            limited = pd.concat(groups, ignore_index=False)
            if len(limited) < max_rows:
                remaining = df.drop(limited.index).head(max_rows - len(limited))
                limited = pd.concat([limited, remaining], ignore_index=False)
            return limited.head(max_rows).reset_index(drop=True).copy()
        return df.head(max_rows).copy()
    return df


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_dir)
    include_npr = not args.skip_npr

    scorer = CausalLMScorer(model_name_or_path=args.model, device=args.device)
    perturbation_generator = None
    if include_npr:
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

    all_metrics: Dict[str, object] = {
        "reference_model": args.model,
        "perturbation_model": None if args.skip_npr else args.perturb_model,
        "n_perturbations": args.n_perturbations if include_npr else 0,
        "pct_words_masked": args.pct_words_masked,
        "span_length": args.span_length,
        "buffer_size": args.buffer_size,
        "datasets": {},
    }

    datasets = {
        "instruction": args.instruction_dataset,
        "content": args.content_dataset,
    }

    for dataset_name, dataset_path in datasets.items():
        original_df = pd.read_csv(dataset_path)
        original_df = maybe_limit_rows(original_df, args.max_rows)
        feature_df = build_feature_rows(
            original_df,
            dataset_name=dataset_name,
            extractor=extractor,
            include_npr=include_npr,
            progress_every=args.progress_every,
        )
        feature_df.to_csv(output_dirs["features"] / f"{dataset_name}_features.csv", index=False)

        evaluated_df, dataset_metrics = evaluate_dataset(feature_df, include_npr=include_npr)
        merged_df = merge_predictions(original_df, evaluated_df)
        merged_df.to_csv(output_dirs["predictions"] / f"{dataset_name}_predictions.csv", index=False)

        all_metrics["datasets"][dataset_name] = dataset_metrics

    with open(output_dirs["base"] / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, ensure_ascii=False, indent=2)

    print(f"Saved DetectLLM results to: {output_dirs['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

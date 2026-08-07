#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from GLTR import GLTRFeatureExtractor, LocalGPT2Scorer
from render_gltr_png import build_image


FEATURE_COLUMNS = [
    "bucket_frac_top_10",
    "bucket_frac_top_100",
    "bucket_frac_top_1000",
    "bucket_frac_gt_1000",
    "bucket_frac_unresolved",
    "mean_rank",
    "median_rank",
    "mean_logprob",
    "mean_top10_entropy",
    "mean_frac_of_top1",
    "scored_tokens",
    "total_tokens",
]


def parse_args() -> argparse.Namespace:
    results_dir = SCRIPT_DIR / "Results" / "gltr_detector"
    parser = argparse.ArgumentParser(
        description=(
            "Run GLTR feature extraction on the 800-row instruction/content datasets, "
            "train a lightweight machine-vs-human detector, and export metrics plus PNG examples."
        )
    )
    parser.add_argument(
        "--instruction-dataset",
        type=Path,
        default=SCRIPT_DIR / "Datasets" / "instruction" / "instruction_sampled_800.csv",
        help="Path to the 800-row instruction dataset.",
    )
    parser.add_argument(
        "--content-dataset",
        type=Path,
        default=SCRIPT_DIR / "Datasets" / "content" / "content_sampled_800.csv",
        help="Path to the 800-row content dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=results_dir,
        help="Directory for predictions, metrics, and visualization outputs.",
    )
    parser.add_argument("--model", default="gpt2", help="Local GLTR reference model.")
    parser.add_argument("--device", default="auto", help="GLTR device: auto/cpu/cuda.")
    parser.add_argument("--pred-topk", type=int, default=40, help="GLTR top-k candidates to keep.")
    parser.add_argument("--entropy-k", type=int, default=10, help="GLTR entropy candidate count.")
    parser.add_argument("--bucket-1", type=int, default=10, help="First GLTR bucket threshold.")
    parser.add_argument("--bucket-2", type=int, default=100, help="Second GLTR bucket threshold.")
    parser.add_argument("--bucket-3", type=int, default=1000, help="Third GLTR bucket threshold.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for cross-validation and visualization sampling.",
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
        help="Number of stratified CV folds for the GLTR detector.",
    )
    parser.add_argument(
        "--visual-only",
        action="store_true",
        help="Skip feature extraction/training and only redraw the selected visualization PNGs from prediction CSVs.",
    )
    parser.add_argument(
        "--visual-errors-only",
        action="store_true",
        help="Skip feature extraction/training and only draw one misclassified GLTR example per subgroup.",
    )
    return parser.parse_args()


def ensure_output_dirs(base_dir: Path) -> Dict[str, Path]:
    features_dir = base_dir / "features"
    predictions_dir = base_dir / "predictions"
    visual_dir = base_dir / "visualizations"
    example_json_dir = visual_dir / "json"
    example_png_dir = visual_dir / "png"
    error_dir = visual_dir / "misclassified"
    error_json_dir = error_dir / "json"
    error_png_dir = error_dir / "png"
    for path in [
        base_dir,
        features_dir,
        predictions_dir,
        visual_dir,
        example_json_dir,
        example_png_dir,
        error_dir,
        error_json_dir,
        error_png_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return {
        "base": base_dir,
        "features": features_dir,
        "predictions": predictions_dir,
        "visualizations": visual_dir,
        "example_json": example_json_dir,
        "example_png": example_png_dir,
        "error_dir": error_dir,
        "error_json": error_json_dir,
        "error_png": error_png_dir,
    }


def machine_target(value: str) -> int:
    return 1 if str(value).strip().lower() == "machine" else 0


def build_feature_row(summary: Dict[str, object]) -> Dict[str, float]:
    fractions = summary["bucket_fractions"]
    return {
        "bucket_frac_top_10": float(fractions.get("top_10", 0.0)),
        "bucket_frac_top_100": float(fractions.get("top_100", 0.0)),
        "bucket_frac_top_1000": float(fractions.get("top_1000", 0.0)),
        "bucket_frac_gt_1000": float(fractions.get(">1000", 0.0)),
        "bucket_frac_unresolved": float(fractions.get("unresolved", 0.0)),
        "mean_rank": float(summary["mean_rank"] or 0.0),
        "median_rank": float(summary["median_rank"] or 0.0),
        "mean_logprob": float(summary["mean_logprob"] or 0.0),
        "mean_top10_entropy": float(summary["mean_top10_entropy"] or 0.0),
        "mean_frac_of_top1": float(summary["mean_frac_of_top1"] or 0.0),
        "scored_tokens": float(summary["scored_tokens"]),
        "total_tokens": float(summary["total_tokens"]),
    }


def truncate_for_gltr(text: str, scorer: LocalGPT2Scorer) -> Tuple[str, int, int, int]:
    token_ids = scorer.tokenizer(text, add_special_tokens=False)["input_ids"]
    original_token_count = len(token_ids)
    max_positions = int(getattr(scorer.model.config, "n_positions", 1024))
    start_token_len = int(len(scorer.start_token))
    allowed_tokens = max(1, max_positions - start_token_len)
    if original_token_count <= allowed_tokens:
        return text, original_token_count, original_token_count, 0

    truncated_ids = token_ids[:allowed_tokens]
    truncated_text = scorer.tokenizer.decode(truncated_ids, clean_up_tokenization_spaces=False)
    return truncated_text, original_token_count, len(truncated_ids), 1


def extract_dataset_features(
    df: pd.DataFrame,
    text_column: str,
    dataset_name: str,
    extractor: GLTRFeatureExtractor,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    total = len(df)
    truncated_rows = 0
    for idx, row in df.reset_index(drop=True).iterrows():
        raw_text = str(row[text_column])
        text, original_token_count, effective_token_count, was_truncated = truncate_for_gltr(
            raw_text, extractor.scorer
        )
        truncated_rows += was_truncated
        result = extractor.check_probabilities(text)
        feature_row = {
            "dataset_name": dataset_name,
            "row_id": idx,
            "text_column": text_column,
            "target_is_machine": machine_target(row["writing_style"]),
            "gltr_reference_model": result["reference_model"],
            "original_token_count": original_token_count,
            "effective_token_count": effective_token_count,
            "was_truncated": was_truncated,
        }
        feature_row.update(build_feature_row(result["summary"]))
        rows.append(feature_row)
        if (idx + 1) % 50 == 0 or idx + 1 == total:
            print(
                f"[{dataset_name}] extracted GLTR features for {idx + 1}/{total} rows "
                f"(truncated so far: {truncated_rows})",
                flush=True,
            )
    return pd.DataFrame(rows)


def evaluate_detector(feature_df: pd.DataFrame, seed: int, splits: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    X = feature_df[FEATURE_COLUMNS]
    y = feature_df["target_is_machine"].astype(int)

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    pred_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    pred_label = (pred_prob >= 0.5).astype(int)

    enriched = feature_df.copy()
    enriched["pred_machine_prob"] = pred_prob
    enriched["pred_is_machine"] = pred_label
    enriched["pred_writing_style"] = enriched["pred_is_machine"].map({0: "human_or_handwritten", 1: "machine"})
    enriched["prediction_correct"] = (enriched["pred_is_machine"] == enriched["target_is_machine"]).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y, pred_label)),
        "precision": float(precision_score(y, pred_label, zero_division=0)),
        "recall": float(recall_score(y, pred_label, zero_division=0)),
        "f1": float(f1_score(y, pred_label, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, pred_prob)),
        "confusion_matrix": confusion_matrix(y, pred_label).tolist(),
        "rows": int(len(feature_df)),
        "machine_rows": int(y.sum()),
        "human_rows": int((1 - y).sum()),
    }
    return enriched, metrics


def merge_predictions(original_df: pd.DataFrame, feature_df: pd.DataFrame) -> pd.DataFrame:
    merged = original_df.reset_index(drop=True).copy()
    for col in feature_df.columns:
        if col in {"dataset_name", "row_id"}:
            continue
        merged[col] = feature_df[col].values
    return merged


def pick_visual_examples(df: pd.DataFrame, dataset_name: str, seed: int) -> pd.DataFrame:
    if dataset_name == "instruction":
        class_cols = ["writing_style", "instruction_type"]
    else:
        class_cols = ["writing_style", "content_type"]

    chosen = []
    for values, subset in df.groupby(class_cols, sort=True):
        sampled = subset.sample(n=1, random_state=seed)
        chosen.append(sampled)
    out = pd.concat(chosen, ignore_index=True)
    return out


def pick_misclassified_examples(df: pd.DataFrame, dataset_name: str, seed: int) -> pd.DataFrame:
    if dataset_name == "instruction":
        class_cols = ["writing_style", "instruction_type"]
    else:
        class_cols = ["writing_style", "content_type"]

    chosen = []
    for _, subset in df.groupby(class_cols, sort=True):
        wrong = subset[subset["prediction_correct"] == 0]
        if wrong.empty:
            continue
        chosen.append(wrong.sample(n=1, random_state=seed))
    if not chosen:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(chosen, ignore_index=True)


def visualization_stem(dataset_name: str, row: pd.Series) -> str:
    if dataset_name == "instruction":
        return f"instruction_{row['writing_style']}_{row['instruction_type']}"
    return f"content_{row['writing_style']}_{row['content_type']}"


def normalize_writing_label(value: str) -> str:
    value = str(value).strip().lower()
    if value == "human":
        return "human"
    if value == "handwritten":
        return "handwritten"
    if value == "machine":
        return "machine"
    return str(value)


def render_examples(
    df: pd.DataFrame,
    dataset_name: str,
    text_column: str,
    extractor: GLTRFeatureExtractor,
    dirs: Dict[str, Path],
    seed: int,
    errors_only: bool = False,
) -> pd.DataFrame:
    selected = (
        pick_misclassified_examples(df, dataset_name, seed)
        if errors_only
        else pick_visual_examples(df, dataset_name, seed)
    )
    records = []
    for _, row in selected.iterrows():
        text, _, _, _ = truncate_for_gltr(str(row[text_column]), extractor.scorer)
        result = extractor.check_probabilities(text)
        if dataset_name == "instruction":
            class_type = row["instruction_type"]
        else:
            class_type = row["content_type"]
        result["visualization_metadata"] = {
            "dataset_name": dataset_name,
            "class_type": class_type,
            "ground_truth_writing": normalize_writing_label(row["writing_style"]),
            "predicted_writing": normalize_writing_label(row.get("pred_writing_style", "")),
            "pred_machine_prob": float(row["pred_machine_prob"]) if "pred_machine_prob" in row and pd.notna(row["pred_machine_prob"]) else None,
            "prediction_correct": "wrong" if int(row.get("prediction_correct", 1)) == 0 else "correct",
        }
        stem = visualization_stem(dataset_name, row)
        if errors_only:
            stem = f"{stem}_misclassified"
            json_path = dirs["error_json"] / f"{stem}.json"
            png_path = dirs["error_png"] / f"{stem}.png"
        else:
            json_path = dirs["example_json"] / f"{stem}.json"
            png_path = dirs["example_png"] / f"{stem}.png"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        build_image(result).save(png_path)
        record = {
            "dataset_name": dataset_name,
            "writing_style": row["writing_style"],
            "text_column": text_column,
            "json_path": str(json_path),
            "png_path": str(png_path),
        }
        if dataset_name == "instruction":
            record["class_type"] = row["instruction_type"]
        else:
            record["class_type"] = row["content_type"]
        record["ground_truth_writing"] = normalize_writing_label(row["writing_style"])
        record["predicted_writing"] = normalize_writing_label(row.get("pred_writing_style", ""))
        record["pred_machine_prob"] = row.get("pred_machine_prob", None)
        records.append(record)
        print(f"[{dataset_name}] wrote {'misclassified ' if errors_only else ''}visualization: {png_path}", flush=True)
    return pd.DataFrame(records)


def main() -> int:
    args = parse_args()
    dirs = ensure_output_dirs(args.output_dir)

    instruction_df = pd.read_csv(args.instruction_dataset)
    content_df = pd.read_csv(args.content_dataset)

    print("Loading local GLTR scorer...", flush=True)
    scorer = LocalGPT2Scorer(model_name_or_path=args.model, device=args.device)
    extractor = GLTRFeatureExtractor(
        scorer=scorer,
        pred_topk=args.pred_topk,
        entropy_k=args.entropy_k,
        buckets=(args.bucket_1, args.bucket_2, args.bucket_3),
    )

    if args.visual_only:
        instruction_pred_path = dirs["predictions"] / "instruction_predictions.csv"
        content_pred_path = dirs["predictions"] / "content_predictions.csv"
        instruction_pred_df = pd.read_csv(instruction_pred_path)
        content_pred_df = pd.read_csv(content_pred_path)
        visual_records = pd.concat(
            [
                render_examples(instruction_pred_df, "instruction", "instruction", extractor, dirs, args.seed),
                render_examples(content_pred_df, "content", "content", extractor, dirs, args.seed),
            ],
            ignore_index=True,
        )
        visual_records.to_csv(dirs["visualizations"] / "selected_examples.csv", index=False)
        print(f"Visualization-only refresh completed: {dirs['visualizations']}", flush=True)
        return 0

    if args.visual_errors_only:
        instruction_pred_path = dirs["predictions"] / "instruction_predictions.csv"
        content_pred_path = dirs["predictions"] / "content_predictions.csv"
        instruction_pred_df = pd.read_csv(instruction_pred_path)
        content_pred_df = pd.read_csv(content_pred_path)
        error_records = pd.concat(
            [
                render_examples(
                    instruction_pred_df,
                    "instruction",
                    "instruction",
                    extractor,
                    dirs,
                    args.seed,
                    errors_only=True,
                ),
                render_examples(
                    content_pred_df,
                    "content",
                    "content",
                    extractor,
                    dirs,
                    args.seed,
                    errors_only=True,
                ),
            ],
            ignore_index=True,
        )
        error_records.to_csv(dirs["error_dir"] / "selected_misclassified_examples.csv", index=False)
        print(f"Misclassified visualization refresh completed: {dirs['error_dir']}", flush=True)
        return 0

    instruction_features = extract_dataset_features(instruction_df, "instruction", "instruction", extractor)
    content_features = extract_dataset_features(content_df, "content", "content", extractor)

    instruction_eval, instruction_metrics = evaluate_detector(instruction_features, args.seed, args.splits)
    content_eval, content_metrics = evaluate_detector(content_features, args.seed, args.splits)

    instruction_out = merge_predictions(instruction_df, instruction_eval)
    content_out = merge_predictions(content_df, content_eval)

    instruction_feature_path = dirs["features"] / "instruction_gltr_features.csv"
    content_feature_path = dirs["features"] / "content_gltr_features.csv"
    instruction_pred_path = dirs["predictions"] / "instruction_predictions.csv"
    content_pred_path = dirs["predictions"] / "content_predictions.csv"

    instruction_features.to_csv(instruction_feature_path, index=False)
    content_features.to_csv(content_feature_path, index=False)
    instruction_out.to_csv(instruction_pred_path, index=False)
    content_out.to_csv(content_pred_path, index=False)

    visual_records = pd.concat(
        [
            render_examples(instruction_out, "instruction", "instruction", extractor, dirs, args.seed),
            render_examples(content_out, "content", "content", extractor, dirs, args.seed),
        ],
        ignore_index=True,
    )
    visual_records.to_csv(dirs["visualizations"] / "selected_examples.csv", index=False)

    overall_df = pd.concat([instruction_eval, content_eval], ignore_index=True)
    overall_metrics = {
        "accuracy": float(accuracy_score(overall_df["target_is_machine"], overall_df["pred_is_machine"])),
        "precision": float(precision_score(overall_df["target_is_machine"], overall_df["pred_is_machine"], zero_division=0)),
        "recall": float(recall_score(overall_df["target_is_machine"], overall_df["pred_is_machine"], zero_division=0)),
        "f1": float(f1_score(overall_df["target_is_machine"], overall_df["pred_is_machine"], zero_division=0)),
        "roc_auc": float(roc_auc_score(overall_df["target_is_machine"], overall_df["pred_machine_prob"])),
        "confusion_matrix": confusion_matrix(overall_df["target_is_machine"], overall_df["pred_is_machine"]).tolist(),
        "rows": int(len(overall_df)),
    }

    metrics = {
        "target_definition": "machine-vs-human_or_handwritten based on writing_style",
        "reference_model": args.model,
        "instruction": instruction_metrics,
        "content": content_metrics,
        "overall": overall_metrics,
    }
    metrics_path = dirs["base"] / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=True), encoding="utf-8")

    print("GLTR detector evaluation completed.", flush=True)
    print(f"Instruction predictions: {instruction_pred_path}", flush=True)
    print(f"Content predictions: {content_pred_path}", flush=True)
    print(f"Metrics: {metrics_path}", flush=True)
    print(f"Visualizations: {dirs['visualizations']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

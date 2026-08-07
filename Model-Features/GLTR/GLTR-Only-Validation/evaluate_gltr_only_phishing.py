#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score, roc_curve


SCRIPT_DIR = Path(__file__).resolve().parent
GLTR_DIR = SCRIPT_DIR.parent
DEFAULT_CONTENT_PREDICTIONS = GLTR_DIR / "Results" / "gltr_detector" / "predictions" / "content_predictions.csv"
DEFAULT_INSTRUCTION_PREDICTIONS = GLTR_DIR / "Results" / "gltr_detector" / "predictions" / "instruction_predictions.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "Results"


FEATURE_SPECS = [
    {"name": "bucket_frac_top_10", "pretty": "Top-10 Fraction"},
    {"name": "bucket_frac_gt_1000", "pretty": ">1000 Fraction"},
    {"name": "mean_rank", "pretty": "Mean Rank"},
    {"name": "mean_logprob", "pretty": "Mean Log-Prob"},
    {"name": "mean_top10_entropy", "pretty": "Top-10 Entropy"},
    {"name": "mean_frac_of_top1", "pretty": "Frac of Top-1"},
]


DATASET_SPECS = {
    "content": {
        "path_arg": "content_predictions",
        "style_column": "writing_style",
        "style_map": {"handwritten": "human", "machine": "machine"},
        "label_column": "content_type",
        "positive_value": "malicious",
        "positive_name": "phishing",
        "negative_name": "benign",
    },
    "instruction": {
        "path_arg": "instruction_predictions",
        "style_column": "writing_style",
        "style_map": {"human": "human", "machine": "machine"},
        "label_column": "instruction_type",
        "positive_value": "injection",
        "positive_name": "injection",
        "negative_name": "benign",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate phishing/injection-vs-benign separability using GLTR-native features only."
    )
    parser.add_argument("--content-predictions", type=Path, default=DEFAULT_CONTENT_PREDICTIONS)
    parser.add_argument("--instruction-predictions", type=Path, default=DEFAULT_INSTRUCTION_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def ensure_output_dirs(base_dir: Path) -> Dict[str, Path]:
    plots_dir = base_dir / "plots"
    tables_dir = base_dir / "tables"
    for path in [base_dir, plots_dir, tables_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "plots": plots_dir, "tables": tables_dir}


def load_data(dataset_name: str, path: Path) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_name]
    df = pd.read_csv(path).copy()
    df["dataset_name"] = dataset_name
    df["style_group"] = df[spec["style_column"]].astype(str).str.lower().map(spec["style_map"])
    df["positive_label"] = (df[spec["label_column"]].astype(str).str.lower() == spec["positive_value"]).astype(int)
    df["positive_name"] = spec["positive_name"]
    df["negative_name"] = spec["negative_name"]
    return df


def evaluate_subset(df: pd.DataFrame, subset_name: str) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    y = df["positive_label"].astype(int).to_numpy()
    positive_name = str(df["positive_name"].iloc[0])
    negative_name = str(df["negative_name"].iloc[0])
    rows: List[Dict[str, object]] = []
    curves: Dict[str, Dict[str, object]] = {}

    for spec in FEATURE_SPECS:
        feature = spec["name"]
        raw_scores = df[feature].astype(float).to_numpy()
        negative_mean = float(df.loc[df["positive_label"] == 0, feature].mean())
        positive_mean = float(df.loc[df["positive_label"] == 1, feature].mean())
        positive_higher = positive_mean >= negative_mean
        oriented_scores = raw_scores if positive_higher else -raw_scores
        raw_auc = float(roc_auc_score(y, raw_scores))
        directed_auc = float(roc_auc_score(y, oriented_scores))
        fpr, tpr, _ = roc_curve(y, oriented_scores)
        rows.append(
            {
                "subset": subset_name,
                "positive_name": positive_name,
                "negative_name": negative_name,
                "feature": feature,
                "pretty_feature": spec["pretty"],
                "rows": int(len(df)),
                f"{negative_name}_rows": int((1 - y).sum()),
                f"{positive_name}_rows": int(y.sum()),
                f"{negative_name}_mean": negative_mean,
                f"{positive_name}_mean": positive_mean,
                f"{positive_name}_higher_than_{negative_name}": bool(positive_higher),
                "raw_auc": raw_auc,
                "directed_auc": directed_auc,
            }
        )
        curves[feature] = {
            "pretty": spec["pretty"],
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "directed_auc": directed_auc,
            "positive_higher": positive_higher,
        }

    return pd.DataFrame(rows), curves


def _draw_text(draw: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, font: ImageFont.ImageFont, fill: str) -> None:
    draw.text((int(xy[0]), int(xy[1])), text, font=font, fill=fill)


def _hist_density(values: np.ndarray, bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(values, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return centers, hist


def draw_distribution_grid(
    df: pd.DataFrame,
    dataset_name: str,
    subset_name: str,
    metrics_df: pd.DataFrame,
    output_path: Path,
) -> None:
    positive_name = str(df["positive_name"].iloc[0])
    negative_name = str(df["negative_name"].iloc[0])
    image = Image.new("RGB", (1600, 980), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()

    _draw_text(draw, (24, 18), f"{dataset_name.title()} | {subset_name.title()} | GLTR-only", title_font, "#111111")
    _draw_text(draw, (24, 38), f"Blue = {negative_name} | Red = {positive_name} | Positive class = {positive_name}", font, "#444444")

    panel_boxes = [
        (30, 80, 520, 470),
        (555, 80, 1045, 470),
        (1080, 80, 1570, 470),
        (30, 530, 520, 920),
        (555, 530, 1045, 920),
        (1080, 530, 1570, 920),
    ]
    colors = {negative_name: (31, 119, 180), positive_name: (214, 39, 40)}

    for spec, box in zip(FEATURE_SPECS, panel_boxes):
        left, top, right, bottom = box
        width = right - left
        plot_left = left + 58
        plot_right = right - 15
        plot_top = top + 28
        plot_bottom = bottom - 45
        plot_width = plot_right - plot_left
        plot_height = plot_bottom - plot_top
        draw.rectangle(box, outline=(40, 40, 40), width=1)

        metric_row = metrics_df.loc[metrics_df["feature"] == spec["name"]].iloc[0]
        title = f"{spec['pretty']} | AUC={metric_row['directed_auc']:.3f}"
        direction = f"{positive_name} higher" if metric_row[f"{positive_name}_higher_than_{negative_name}"] else f"{positive_name} lower"
        _draw_text(draw, (left + 10, top + 6), title, title_font, "#111111")
        _draw_text(draw, (left + 10, top + 18), direction, font, "#666666")
        draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(30, 30, 30), width=1)
        draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(30, 30, 30), width=1)

        negative_vals = df.loc[df["positive_label"] == 0, spec["name"]].to_numpy(dtype=float)
        positive_vals = df.loc[df["positive_label"] == 1, spec["name"]].to_numpy(dtype=float)
        all_values = np.concatenate([negative_vals, positive_vals])
        x_min = float(np.percentile(all_values, 1))
        x_max = float(np.percentile(all_values, 99))
        if x_max <= x_min:
            x_min = float(all_values.min())
            x_max = float(all_values.max()) + 1e-12
        bins = np.linspace(x_min, x_max, 60)
        curves = {}
        y_max = 0.0
        for name, values in {negative_name: negative_vals, positive_name: positive_vals}.items():
            xs, ys = _hist_density(values, bins)
            curves[name] = (xs, ys)
            if ys.size:
                y_max = max(y_max, float(ys.max()))
        y_max = max(y_max * 1.10, 1e-6)

        for tick_idx in range(5):
            ratio = tick_idx / 4
            tick_y = plot_bottom - ratio * plot_height
            tick_val = ratio * y_max
            draw.line((plot_left - 5, tick_y, plot_left, tick_y), fill=(30, 30, 30), width=1)
            _draw_text(draw, (left + 4, tick_y - 7), f"{tick_val:.3f}", font, "#444444")

        for tick_idx in range(5):
            ratio = tick_idx / 4
            tick_x = plot_left + ratio * plot_width
            tick_val = x_min + ratio * (x_max - x_min)
            draw.line((tick_x, plot_bottom, tick_x, plot_bottom + 5), fill=(30, 30, 30), width=1)
            _draw_text(draw, (tick_x - 20, plot_bottom + 10), f"{tick_val:.3g}", font, "#444444")

        for name, values in {negative_name: negative_vals, positive_name: positive_vals}.items():
            xs, ys = curves[name]
            pts: List[Tuple[int, int]] = []
            for x_val, y_val in zip(xs, ys):
                px = plot_left + int(((x_val - x_min) / max(x_max - x_min, 1e-12)) * plot_width)
                py = plot_bottom - int((y_val / y_max) * plot_height)
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=colors[name], width=3)
            mean_val = float(values.mean())
            mean_x = plot_left + int(((mean_val - x_min) / max(x_max - x_min, 1e-12)) * plot_width)
            draw.line((mean_x, plot_top, mean_x, plot_bottom), fill=colors[name], width=1)

        legend_y = top + 40
        draw.line((right - 160, legend_y, right - 142, legend_y), fill=colors[negative_name], width=3)
        _draw_text(draw, (right - 136, legend_y - 6), negative_name, font, "#222222")
        draw.line((right - 160, legend_y + 18, right - 142, legend_y + 18), fill=colors[positive_name], width=3)
        _draw_text(draw, (right - 136, legend_y + 12), positive_name, font, "#222222")

    image.save(output_path)


def draw_roc_grid(
    dataset_name: str,
    positive_name: str,
    negative_name: str,
    curve_payloads: Dict[str, Dict[str, Dict[str, object]]],
    output_path: Path,
) -> None:
    image = Image.new("RGB", (1400, 720), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()
    _draw_text(draw, (24, 18), f"{dataset_name.title()} GLTR-only ROC curves", title_font, "#111111")
    _draw_text(draw, (24, 38), f"{positive_name} vs {negative_name} | Curves use the direction that maximizes AUROC.", font, "#444444")

    panel_boxes = {"human": (40, 90, 670, 680), "machine": (730, 90, 1360, 680)}
    colors = {
        "bucket_frac_top_10": (31, 119, 180),
        "bucket_frac_gt_1000": (44, 160, 44),
        "mean_rank": (214, 39, 40),
        "mean_logprob": (255, 127, 14),
        "mean_top10_entropy": (148, 103, 189),
        "mean_frac_of_top1": (140, 86, 75),
    }

    for subset_name, box in panel_boxes.items():
        left, top, right, bottom = box
        plot_left = left + 50
        plot_right = right - 20
        plot_top = top + 30
        plot_bottom = bottom - 45
        plot_width = plot_right - plot_left
        plot_height = plot_bottom - plot_top
        draw.rectangle(box, outline=(40, 40, 40), width=1)
        _draw_text(draw, (left + 10, top + 6), f"{subset_name.title()} subset", title_font, "#111111")
        draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(30, 30, 30), width=1)
        draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(30, 30, 30), width=1)
        draw.line((plot_left, plot_bottom, plot_right, plot_top), fill=(180, 180, 180), width=1)

        for tick_idx in range(6):
            ratio = tick_idx / 5
            tick_x = plot_left + ratio * plot_width
            tick_y = plot_bottom - ratio * plot_height
            val = ratio
            draw.line((tick_x, plot_bottom, tick_x, plot_bottom + 5), fill=(30, 30, 30), width=1)
            draw.line((plot_left - 5, tick_y, plot_left, tick_y), fill=(30, 30, 30), width=1)
            _draw_text(draw, (tick_x - 8, plot_bottom + 10), f"{val:.1f}", font, "#444444")
            _draw_text(draw, (left + 4, tick_y - 7), f"{val:.1f}", font, "#444444")

        legend_y = top + 38
        for idx, spec in enumerate(FEATURE_SPECS):
            curve = curve_payloads[subset_name][spec["name"]]
            pts: List[Tuple[int, int]] = []
            for fpr, tpr in zip(curve["fpr"], curve["tpr"]):
                px = plot_left + int(fpr * plot_width)
                py = plot_bottom - int(tpr * plot_height)
                pts.append((px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=colors[spec["name"]], width=3)
            item_y = legend_y + idx * 18
            draw.line((right - 235, item_y, right - 217, item_y), fill=colors[spec["name"]], width=3)
            _draw_text(draw, (right - 211, item_y - 6), f"{spec['pretty']} {curve['directed_auc']:.3f}", font, "#222222")

    image.save(output_path)


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_dir)

    dataset_paths = {
        "content": args.content_predictions,
        "instruction": args.instruction_predictions,
    }

    all_metrics_frames: List[pd.DataFrame] = []
    summary_payload: Dict[str, object] = {"datasets": {}, "feature_names": [spec["name"] for spec in FEATURE_SPECS]}

    for dataset_name, dataset_path in dataset_paths.items():
        df = load_data(dataset_name, dataset_path)
        spec = DATASET_SPECS[dataset_name]
        subsets = {
            "human": df[df["style_group"] == "human"].copy(),
            "machine": df[df["style_group"] == "machine"].copy(),
        }

        dataset_metric_frames: List[pd.DataFrame] = []
        curve_payloads: Dict[str, Dict[str, Dict[str, object]]] = {}
        for subset_name, subset_df in subsets.items():
            metrics_df, curves = evaluate_subset(subset_df, subset_name)
            metrics_df.insert(0, "dataset_name", dataset_name)
            metrics_df.to_csv(output_dirs["tables"] / f"{dataset_name}_{subset_name}_gltr_only_auc.csv", index=False)
            draw_distribution_grid(
                subset_df,
                dataset_name=dataset_name,
                subset_name=subset_name,
                metrics_df=metrics_df,
                output_path=output_dirs["plots"] / f"{dataset_name}_{subset_name}_gltr_only_distributions.png",
            )
            dataset_metric_frames.append(metrics_df)
            curve_payloads[subset_name] = curves

        dataset_metrics = pd.concat(dataset_metric_frames, ignore_index=True)
        dataset_metrics.to_csv(output_dirs["tables"] / f"{dataset_name}_gltr_only_auc_summary.csv", index=False)
        draw_roc_grid(
            dataset_name=dataset_name,
            positive_name=spec["positive_name"],
            negative_name=spec["negative_name"],
            curve_payloads=curve_payloads,
            output_path=output_dirs["plots"] / f"{dataset_name}_gltr_only_roc_curves.png",
        )
        all_metrics_frames.append(dataset_metrics)
        summary_payload["datasets"][dataset_name] = {
            "rows": int(len(df)),
            "human_rows": int(len(subsets["human"])),
            "machine_rows": int(len(subsets["machine"])),
            "source_predictions": str(dataset_path),
        }

    all_metrics = pd.concat(all_metrics_frames, ignore_index=True)
    all_metrics.to_csv(output_dirs["tables"] / "all_gltr_only_auc_summary.csv", index=False)

    with open(output_dirs["base"] / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

    print(f"Saved GLTR-only phishing/injection validation outputs to: {output_dirs['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

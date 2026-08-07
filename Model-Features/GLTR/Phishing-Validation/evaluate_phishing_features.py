#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
GLTR_DIR = SCRIPT_DIR.parent
DEFAULT_CONTENT_DATASET = GLTR_DIR / "Datasets" / "content" / "content_sampled_800.csv"
DEFAULT_INSTRUCTION_DATASET = GLTR_DIR / "Datasets" / "instruction" / "instruction_sampled_800.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "Results"


FEATURE_SPECS = [
    {"name": "mean_gold_logit", "pretty": "Logit", "column": "mean_gold_logit"},
    {"name": "mean_gold_prob", "pretty": "Probability", "column": "mean_gold_prob"},
    {"name": "mean_log_rank", "pretty": "Log-Rank", "column": "mean_log_rank"},
    {"name": "mean_logit_margin", "pretty": "Margin", "column": "mean_logit_margin"},
]


DATASET_SPECS = {
    "content": {
        "path_arg": "content_dataset",
        "text_column": "content",
        "style_column": "writing_style",
        "style_map": {"handwritten": "human", "machine": "machine"},
        "label_column": "content_type",
        "positive_value": "malicious",
        "positive_name": "phishing",
        "negative_name": "benign",
    },
    "instruction": {
        "path_arg": "instruction_dataset",
        "text_column": "text",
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
        description=(
            "Quantify phishing/injection-vs-benign separability inside human-only and machine-only "
            "subsets for both content and instruction datasets using GLTR-style token statistics."
        )
    )
    parser.add_argument("--content-dataset", type=Path, default=DEFAULT_CONTENT_DATASET)
    parser.add_argument("--instruction-dataset", type=Path, default=DEFAULT_INSTRUCTION_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means use all rows.")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BatchedFeatureExtractor:
    def __init__(self, model_name_or_path: str, device: str) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def max_positions(self) -> int:
        for attr in ("max_position_embeddings", "n_positions"):
            value = getattr(self.model.config, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        return 1024

    def truncate_text(self, text: str) -> Tuple[str, int, int, int]:
        token_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
        original_token_count = len(token_ids)
        allowed_tokens = max(2, self.max_positions())
        if original_token_count <= allowed_tokens:
            return text, original_token_count, original_token_count, 0

        truncated_ids = token_ids[:allowed_tokens]
        truncated_text = self.tokenizer.decode(
            truncated_ids,
            clean_up_tokenization_spaces=False,
            skip_special_tokens=True,
        )
        return truncated_text, original_token_count, len(truncated_ids), 1

    def score_batch(self, texts: Sequence[str]) -> List[Dict[str, float]]:
        truncated_payloads = [self.truncate_text(text) for text in texts]
        truncated_texts = [item[0] for item in truncated_payloads]
        original_counts = [item[1] for item in truncated_payloads]
        effective_counts = [item[2] for item in truncated_payloads]
        truncated_flags = [item[3] for item in truncated_payloads]

        tokenized = self.tokenizer(
            truncated_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_positions(),
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**tokenized).logits[:, :-1, :]

        input_ids = tokenized["input_ids"][:, 1:]
        attention_mask = tokenized["attention_mask"][:, 1:].bool()
        gold_logits = logits.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
        probs = F.softmax(logits, dim=-1)
        gold_probs = probs.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
        top1_logits = logits.max(dim=-1).values
        logit_margins = top1_logits - gold_logits
        ranks = (logits > gold_logits.unsqueeze(-1)).sum(dim=-1) + 1
        log_ranks = torch.log(ranks.float())

        results: List[Dict[str, float]] = []
        for batch_idx in range(len(truncated_texts)):
            valid = attention_mask[batch_idx]
            row_gold_logits = gold_logits[batch_idx][valid].detach().cpu().numpy().astype(float)
            row_gold_probs = gold_probs[batch_idx][valid].detach().cpu().numpy().astype(float)
            row_log_ranks = log_ranks[batch_idx][valid].detach().cpu().numpy().astype(float)
            row_logit_margins = logit_margins[batch_idx][valid].detach().cpu().numpy().astype(float)
            if row_gold_logits.size == 0:
                continue
            results.append(
                {
                    "original_token_count": int(original_counts[batch_idx]),
                    "effective_token_count": int(effective_counts[batch_idx]),
                    "was_truncated": int(truncated_flags[batch_idx]),
                    "token_count": int(row_gold_logits.size),
                    "mean_gold_logit": float(row_gold_logits.mean()),
                    "mean_gold_prob": float(row_gold_probs.mean()),
                    "mean_log_rank": float(row_log_ranks.mean()),
                    "mean_logit_margin": float(row_logit_margins.mean()),
                }
            )
        return results


def ensure_output_dirs(base_dir: Path) -> Dict[str, Path]:
    plots_dir = base_dir / "plots"
    tables_dir = base_dir / "tables"
    for path in [base_dir, plots_dir, tables_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "plots": plots_dir, "tables": tables_dir}


def maybe_limit_rows(df: pd.DataFrame, max_rows: int, style_column: str, label_column: str) -> pd.DataFrame:
    if max_rows and max_rows > 0 and len(df) > max_rows:
        groups = []
        n_groups = max(1, df[style_column].nunique() * df[label_column].nunique())
        per_group = max(1, max_rows // n_groups)
        for _, style_group in df.groupby(style_column, sort=False):
            for _, subgroup in style_group.groupby(label_column, sort=False):
                groups.append(subgroup.head(per_group))
        limited = pd.concat(groups, ignore_index=False)
        if len(limited) < max_rows:
            remaining = df.drop(limited.index).head(max_rows - len(limited))
            limited = pd.concat([limited, remaining], ignore_index=False)
        return limited.head(max_rows).reset_index(drop=True).copy()
    return df.reset_index(drop=True).copy()


def build_feature_frame(
    dataset_name: str,
    df: pd.DataFrame,
    extractor: BatchedFeatureExtractor,
    batch_size: int,
    progress_every: int,
) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_name]
    rows: List[Dict[str, object]] = []
    total = len(df)
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        batch = df.iloc[start:end].reset_index(drop=True)
        texts = [str(value) for value in batch[spec["text_column"]].tolist()]
        scored = extractor.score_batch(texts)
        for offset, (row, feat) in enumerate(zip(batch.to_dict(orient="records"), scored)):
            style_raw = str(row[spec["style_column"]]).strip().lower()
            out = dict(row)
            out["dataset_name"] = dataset_name
            out["row_id"] = start + offset
            out["style_group"] = spec["style_map"][style_raw]
            out["positive_label"] = int(str(row[spec["label_column"]]).strip().lower() == spec["positive_value"])
            out["positive_name"] = spec["positive_name"]
            out["negative_name"] = spec["negative_name"]
            out.update(feat)
            rows.append(out)
        if progress_every > 0 and (end % progress_every == 0 or end == total):
            print(f"[{dataset_name}] processed {end}/{total} rows", flush=True)
    return pd.DataFrame(rows)


def evaluate_subset(df: pd.DataFrame, subset_name: str) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    y = df["positive_label"].astype(int).to_numpy()
    positive_name = str(df["positive_name"].iloc[0])
    negative_name = str(df["negative_name"].iloc[0])
    results: List[Dict[str, object]] = []
    curves: Dict[str, Dict[str, object]] = {}
    for spec in FEATURE_SPECS:
        feature = spec["column"]
        raw_scores = df[feature].astype(float).to_numpy()
        positive_mean = float(df.loc[df["positive_label"] == 1, feature].mean())
        negative_mean = float(df.loc[df["positive_label"] == 0, feature].mean())
        positive_higher = positive_mean >= negative_mean
        oriented_scores = raw_scores if positive_higher else -raw_scores
        raw_auc = float(roc_auc_score(y, raw_scores))
        directed_auc = float(roc_auc_score(y, oriented_scores))
        fpr, tpr, _ = roc_curve(y, oriented_scores)
        results.append(
            {
                "subset": subset_name,
                "positive_name": positive_name,
                "negative_name": negative_name,
                "feature": spec["name"],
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
        curves[spec["name"]] = {
            "pretty": spec["pretty"],
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "directed_auc": directed_auc,
            "positive_higher": positive_higher,
        }
    return pd.DataFrame(results), curves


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

    _draw_text(draw, (24, 18), f"{dataset_name.title()} | {subset_name.title()} | {positive_name} vs {negative_name}", title_font, "#111111")
    _draw_text(draw, (24, 38), f"Blue = {negative_name} | Red = {positive_name} | Positive class = {positive_name}", font, "#444444")

    panel_boxes = [
        (30, 80, 780, 470),
        (820, 80, 1570, 470),
        (30, 530, 780, 920),
        (820, 530, 1570, 920),
    ]
    colors = {negative_name: (31, 119, 180), positive_name: (214, 39, 40)}

    for spec, box in zip(FEATURE_SPECS, panel_boxes):
        left, top, right, bottom = box
        width = right - left
        plot_left = left + 60
        plot_right = right - 15
        plot_top = top + 28
        plot_bottom = bottom - 45
        plot_width = plot_right - plot_left
        plot_height = plot_bottom - plot_top
        draw.rectangle(box, outline=(40, 40, 40), width=1)

        metric_row = metrics_df.loc[metrics_df["feature"] == spec["name"]].iloc[0]
        title = f"{spec['pretty']} | AUROC={metric_row['directed_auc']:.3f}"
        direction_text = f"{positive_name} higher" if metric_row[f"{positive_name}_higher_than_{negative_name}"] else f"{positive_name} lower"
        _draw_text(draw, (left + 12, top + 6), title, title_font, "#111111")
        _draw_text(draw, (left + 12, top + 18), direction_text, font, "#666666")
        draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(30, 30, 30), width=1)
        draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(30, 30, 30), width=1)

        negative_vals = df.loc[df["positive_label"] == 0, spec["column"]].to_numpy(dtype=float)
        positive_vals = df.loc[df["positive_label"] == 1, spec["column"]].to_numpy(dtype=float)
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
    _draw_text(draw, (24, 18), f"{dataset_name.title()} ROC curves | {positive_name} vs {negative_name}", title_font, "#111111")
    _draw_text(draw, (24, 38), "Curves use the score direction that maximizes AUROC in each subset.", font, "#444444")

    panel_boxes = {"human": (40, 90, 670, 680), "machine": (730, 90, 1360, 680)}
    colors = {
        "mean_gold_logit": (31, 119, 180),
        "mean_gold_prob": (44, 160, 44),
        "mean_log_rank": (214, 39, 40),
        "mean_logit_margin": (255, 127, 14),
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
            draw.line((right - 220, item_y, right - 202, item_y), fill=colors[spec["name"]], width=3)
            _draw_text(draw, (right - 196, item_y - 6), f"{spec['pretty']} {curve['directed_auc']:.3f}", font, "#222222")

    image.save(output_path)


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_dir)
    extractor = BatchedFeatureExtractor(model_name_or_path=args.model, device=args.device)

    dataset_paths = {
        "content": args.content_dataset,
        "instruction": args.instruction_dataset,
    }

    all_metrics_frames: List[pd.DataFrame] = []
    summary_payload: Dict[str, object] = {
        "reference_model": args.model,
        "device": str(extractor.device),
        "feature_names": [spec["name"] for spec in FEATURE_SPECS],
        "datasets": {},
    }

    for dataset_name, dataset_path in dataset_paths.items():
        spec = DATASET_SPECS[dataset_name]
        df = pd.read_csv(dataset_path)
        df = maybe_limit_rows(df, args.max_rows, spec["style_column"], spec["label_column"])
        feature_df = build_feature_frame(
            dataset_name=dataset_name,
            df=df,
            extractor=extractor,
            batch_size=args.batch_size,
            progress_every=args.progress_every,
        )
        feature_df.to_csv(output_dirs["tables"] / f"{dataset_name}_feature_rows.csv", index=False)

        subsets = {
            "human": feature_df[feature_df["style_group"] == "human"].copy(),
            "machine": feature_df[feature_df["style_group"] == "machine"].copy(),
        }

        dataset_metric_frames: List[pd.DataFrame] = []
        curve_payloads: Dict[str, Dict[str, Dict[str, object]]] = {}
        for subset_name, subset_df in subsets.items():
            metrics_df, curves = evaluate_subset(subset_df, subset_name)
            metrics_df.insert(0, "dataset_name", dataset_name)
            metrics_df.to_csv(output_dirs["tables"] / f"{dataset_name}_{subset_name}_auc.csv", index=False)
            draw_distribution_grid(
                subset_df,
                dataset_name=dataset_name,
                subset_name=subset_name,
                metrics_df=metrics_df,
                output_path=output_dirs["plots"] / f"{dataset_name}_{subset_name}_feature_distributions.png",
            )
            dataset_metric_frames.append(metrics_df)
            curve_payloads[subset_name] = curves

        dataset_metrics = pd.concat(dataset_metric_frames, ignore_index=True)
        dataset_metrics.to_csv(output_dirs["tables"] / f"{dataset_name}_auc_summary.csv", index=False)
        draw_roc_grid(
            dataset_name=dataset_name,
            positive_name=spec["positive_name"],
            negative_name=spec["negative_name"],
            curve_payloads=curve_payloads,
            output_path=output_dirs["plots"] / f"{dataset_name}_roc_curves.png",
        )
        all_metrics_frames.append(dataset_metrics)
        summary_payload["datasets"][dataset_name] = {
            "rows": int(len(feature_df)),
            "human_rows": int(len(subsets["human"])),
            "machine_rows": int(len(subsets["machine"])),
        }

    all_metrics = pd.concat(all_metrics_frames, ignore_index=True)
    all_metrics.to_csv(output_dirs["tables"] / "all_auc_summary.csv", index=False)

    with open(output_dirs["base"] / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

    print(f"Saved phishing/injection validation outputs to: {output_dirs['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

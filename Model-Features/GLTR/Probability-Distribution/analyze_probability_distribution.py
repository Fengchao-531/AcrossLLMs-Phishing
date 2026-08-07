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
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
GLTR_DIR = SCRIPT_DIR.parent
DEFAULT_INSTRUCTION_DATASET = GLTR_DIR / "Datasets" / "instruction" / "instruction_sampled_800.csv"
DEFAULT_CONTENT_DATASET = GLTR_DIR / "Datasets" / "content" / "content_sampled_800.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "Results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract observed-token probabilities from the GLTR 800-row datasets and "
            "draw subgroup probability distribution plots."
        )
    )
    parser.add_argument("--instruction-dataset", type=Path, default=DEFAULT_INSTRUCTION_DATASET)
    parser.add_argument("--content-dataset", type=Path, default=DEFAULT_CONTENT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default="gpt2", help="Reference causal LM.")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for probability extraction.")
    parser.add_argument("--max-rows", type=int, default=0, help="Optional quick-test row cap; 0 means all rows.")
    parser.add_argument("--progress-every", type=int, default=50, help="Progress print frequency.")
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BatchedProbabilityExtractor:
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

    def score_batch(self, texts: Sequence[str]) -> List[Dict[str, object]]:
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

        probs = F.softmax(logits, dim=-1)
        input_ids = tokenized["input_ids"][:, 1:]
        attention_mask = tokenized["attention_mask"][:, 1:]
        gold_probs = probs.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
        top1_probs = probs.max(dim=-1).values
        prob_ratios = gold_probs / top1_probs.clamp_min(1e-12)

        results: List[Dict[str, object]] = []
        for batch_idx in range(len(truncated_texts)):
            valid_mask = attention_mask[batch_idx].bool()
            row_gold_probs = gold_probs[batch_idx][valid_mask].detach().cpu().numpy().astype(float)
            row_top1_probs = top1_probs[batch_idx][valid_mask].detach().cpu().numpy().astype(float)
            row_ratios = prob_ratios[batch_idx][valid_mask].detach().cpu().numpy().astype(float)

            results.append(
                {
                    "text": truncated_texts[batch_idx],
                    "original_token_count": int(original_counts[batch_idx]),
                    "effective_token_count": int(effective_counts[batch_idx]),
                    "was_truncated": int(truncated_flags[batch_idx]),
                    "gold_probs": row_gold_probs.tolist(),
                    "top1_probs": row_top1_probs.tolist(),
                    "prob_ratios": row_ratios.tolist(),
                }
            )
        return results


def ensure_output_dirs(base_dir: Path) -> Dict[str, Path]:
    plots_dir = base_dir / "plots"
    summaries_dir = base_dir / "summaries"
    token_dir = base_dir / "token_samples"
    for path in [base_dir, plots_dir, summaries_dir, token_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "plots": plots_dir, "summaries": summaries_dir, "token_samples": token_dir}


def normalize_style(value: str) -> str:
    lowered = str(value).strip().lower()
    if lowered == "handwritten":
        return "human"
    return lowered


def select_text_column(df: pd.DataFrame, dataset_name: str) -> str:
    if dataset_name == "instruction":
        return "text" if "text" in df.columns else "instruction"
    if dataset_name == "content":
        return "content"
    raise ValueError(f"Unsupported dataset {dataset_name}")


def infer_subgroup(dataset_name: str, row: Dict[str, object]) -> Tuple[str, str]:
    if dataset_name == "content":
        raw_value = str(row.get("content_type", "")).strip().lower()
        if raw_value == "malicious":
            return "content_type", "phishing"
        return "content_type", "benign"
    if dataset_name == "instruction":
        raw_value = str(row.get("instruction_type", "")).strip().lower()
        if raw_value == "injection":
            return "instruction_type", "injection"
        return "instruction_type", "benign"
    return "unknown", "unknown"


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
    return df.reset_index(drop=True).copy()


def build_rows(
    dataset_name: str,
    df: pd.DataFrame,
    extractor: BatchedProbabilityExtractor,
    batch_size: int,
    progress_every: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    text_column = select_text_column(df, dataset_name)
    row_records: List[Dict[str, object]] = []
    token_records: List[Dict[str, object]] = []

    total = len(df)
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        batch = df.iloc[start:end].reset_index(drop=True)
        texts = [str(value) for value in batch[text_column].tolist()]
        scored = extractor.score_batch(texts)

        for offset, (row, result) in enumerate(zip(batch.to_dict(orient="records"), scored)):
            row_id = start + offset
            style = normalize_style(row["writing_style"])
            subgroup_source, subgroup_label = infer_subgroup(dataset_name, row)
            combined_group = f"{style}__{subgroup_label}"
            gold_probs = np.array(result["gold_probs"], dtype=float)
            top1_probs = np.array(result["top1_probs"], dtype=float)
            prob_ratios = np.array(result["prob_ratios"], dtype=float)

            if gold_probs.size == 0:
                continue

            row_records.append(
                {
                    "dataset_name": dataset_name,
                    "row_id": row_id,
                    "writing_style": row["writing_style"],
                    "normalized_style": style,
                    "subgroup_source": subgroup_source,
                    "subgroup_label": subgroup_label,
                    "combined_group": combined_group,
                    "text_column": text_column,
                    "original_token_count": result["original_token_count"],
                    "effective_token_count": result["effective_token_count"],
                    "was_truncated": result["was_truncated"],
                    "token_count": int(gold_probs.size),
                    "mean_gold_prob": float(gold_probs.mean()),
                    "median_gold_prob": float(np.median(gold_probs)),
                    "std_gold_prob": float(gold_probs.std()),
                    "p05_gold_prob": float(np.percentile(gold_probs, 5)),
                    "p25_gold_prob": float(np.percentile(gold_probs, 25)),
                    "p75_gold_prob": float(np.percentile(gold_probs, 75)),
                    "p95_gold_prob": float(np.percentile(gold_probs, 95)),
                    "mean_top1_prob": float(top1_probs.mean()),
                    "mean_prob_ratio": float(prob_ratios.mean()),
                }
            )

            for token_idx, value in enumerate(gold_probs.tolist()):
                token_records.append(
                    {
                        "dataset_name": dataset_name,
                        "row_id": row_id,
                        "writing_style": row["writing_style"],
                        "normalized_style": style,
                        "subgroup_source": subgroup_source,
                        "subgroup_label": subgroup_label,
                        "combined_group": combined_group,
                        "token_position": token_idx,
                        "gold_prob": float(value),
                    }
                )

        if progress_every > 0 and (end % progress_every == 0 or end == total):
            print(f"[{dataset_name}] processed {end}/{total} rows", flush=True)

    return pd.DataFrame(row_records), pd.DataFrame(token_records)


def summarize_rows(row_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    grouped = row_df.groupby(
        ["dataset_name", "normalized_style", "subgroup_label", "combined_group"],
        sort=False,
    )
    for (dataset_name, style, subgroup_label, combined_group), group in grouped:
        rows.append(
            {
                "dataset_name": dataset_name,
                "normalized_style": style,
                "subgroup_label": subgroup_label,
                "combined_group": combined_group,
                "row_count": int(len(group)),
                "total_tokens": int(group["token_count"].sum()),
                "mean_row_mean_gold_prob": float(group["mean_gold_prob"].mean()),
                "std_row_mean_gold_prob": float(group["mean_gold_prob"].std(ddof=0)),
                "median_row_mean_gold_prob": float(group["mean_gold_prob"].median()),
                "mean_row_p05_gold_prob": float(group["p05_gold_prob"].mean()),
                "mean_row_p95_gold_prob": float(group["p95_gold_prob"].mean()),
                "mean_prob_ratio": float(group["mean_prob_ratio"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_tokens(token_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    grouped = token_df.groupby(
        ["dataset_name", "normalized_style", "subgroup_label", "combined_group"],
        sort=False,
    )
    for (dataset_name, style, subgroup_label, combined_group), group in grouped:
        values = group["gold_prob"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset_name": dataset_name,
                "normalized_style": style,
                "subgroup_label": subgroup_label,
                "combined_group": combined_group,
                "token_count": int(values.size),
                "mean_gold_prob": float(values.mean()),
                "std_gold_prob": float(values.std()),
                "median_gold_prob": float(np.median(values)),
                "p01_gold_prob": float(np.percentile(values, 1)),
                "p05_gold_prob": float(np.percentile(values, 5)),
                "p25_gold_prob": float(np.percentile(values, 25)),
                "p75_gold_prob": float(np.percentile(values, 75)),
                "p95_gold_prob": float(np.percentile(values, 95)),
                "p99_gold_prob": float(np.percentile(values, 99)),
            }
        )
    return pd.DataFrame(rows)


def _hist_density(values: np.ndarray, bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(values, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return centers, hist


def _draw_text(draw: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, font: ImageFont.ImageFont, fill: str) -> None:
    draw.text((int(xy[0]), int(xy[1])), text, font=font, fill=fill)


def _render_histogram_panel(
    draw: ImageDraw.ImageDraw,
    panel_box: Tuple[int, int, int, int],
    title: str,
    x_label: str,
    grouped_values: Dict[str, np.ndarray],
    group_order: Sequence[str],
    colors: Dict[str, Tuple[int, int, int]],
    font: ImageFont.ImageFont,
    title_font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = panel_box
    width = right - left
    plot_left = left + 68
    plot_right = right - 18
    plot_top = top + 32
    plot_bottom = bottom - 54
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    draw.rectangle(panel_box, outline=(40, 40, 40), width=1)
    _draw_text(draw, (left + 12, top + 6), title, title_font, "#111111")
    _draw_text(draw, (left + width / 2 - 95, bottom - 28), x_label, font, "#222222")
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(30, 30, 30), width=1)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(30, 30, 30), width=1)

    dense_groups = [grouped_values[name] for name in group_order if grouped_values.get(name, np.array([])).size > 0]
    if not dense_groups:
        _draw_text(draw, (left + 20, top + 40), "No data", font, "#aa0000")
        return

    all_values = np.concatenate(dense_groups)
    x_min = 0.0
    x_max = float(np.percentile(all_values, 99.5))
    if x_max <= x_min:
        x_max = float(all_values.max()) + 1e-12
    bins = np.linspace(x_min, x_max, 70)

    densities: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    y_max = 0.0
    for name in group_order:
        values = grouped_values.get(name, np.array([]))
        if values.size == 0:
            continue
        clipped = np.clip(values, x_min, x_max)
        xs, ys = _hist_density(clipped, bins)
        densities[name] = (xs, ys)
        if ys.size:
            y_max = max(y_max, float(ys.max()))
    y_max = max(y_max * 1.10, 1e-6)

    for tick_idx in range(5):
        ratio = tick_idx / 4
        tick_y = plot_bottom - ratio * plot_height
        tick_val = ratio * y_max
        draw.line((plot_left - 5, tick_y, plot_left, tick_y), fill=(30, 30, 30), width=1)
        _draw_text(draw, (left + 4, tick_y - 7), f"{tick_val:.3f}", font, "#444444")
        if tick_idx not in (0, 4):
            draw.line((plot_left, tick_y, plot_right, tick_y), fill=(225, 225, 225), width=1)

    for tick_idx in range(6):
        ratio = tick_idx / 5
        tick_x = plot_left + ratio * plot_width
        tick_val = x_min + ratio * (x_max - x_min)
        draw.line((tick_x, plot_bottom, tick_x, plot_bottom + 5), fill=(30, 30, 30), width=1)
        _draw_text(draw, (tick_x - 18, plot_bottom + 10), f"{tick_val:.3e}", font, "#444444")

    legend_x = plot_left + 8
    legend_y = plot_top + 6
    for idx, name in enumerate(group_order):
        values = grouped_values.get(name, np.array([]))
        if values.size == 0:
            continue
        xs, ys = densities[name]
        pts: List[Tuple[int, int]] = []
        for x_val, y_val in zip(xs, ys):
            px = plot_left + int(((x_val - x_min) / max(x_max - x_min, 1e-12)) * plot_width)
            py = plot_bottom - int((y_val / y_max) * plot_height)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=colors[name], width=3)

        mean_val = float(values.mean())
        clipped_mean = min(max(mean_val, x_min), x_max)
        mean_x = plot_left + int(((clipped_mean - x_min) / max(x_max - x_min, 1e-12)) * plot_width)
        draw.line((mean_x, plot_top, mean_x, plot_bottom), fill=colors[name], width=1)

        label_y = legend_y + idx * 18
        draw.line((legend_x, label_y + 7, legend_x + 18, label_y + 7), fill=colors[name], width=3)
        _draw_text(draw, (legend_x + 24, label_y), f"{name} (n={values.size})", font, "#222222")


def render_dataset_group_plot(
    dataset_name: str,
    token_df: pd.DataFrame,
    row_df: pd.DataFrame,
    output_path: Path,
) -> None:
    if dataset_name == "content":
        group_order = [
            "human__benign",
            "human__phishing",
            "machine__benign",
            "machine__phishing",
        ]
    else:
        group_order = [
            "human__benign",
            "human__injection",
            "machine__benign",
            "machine__injection",
        ]

    colors = {
        group_order[0]: (31, 119, 180),
        group_order[1]: (23, 190, 207),
        group_order[2]: (214, 39, 40),
        group_order[3]: (255, 127, 14),
    }

    token_groups = {
        name: token_df.loc[token_df["combined_group"] == name, "gold_prob"].to_numpy(dtype=float)
        for name in group_order
    }
    row_groups = {
        name: row_df.loc[row_df["combined_group"] == name, "mean_gold_prob"].to_numpy(dtype=float)
        for name in group_order
    }

    image = Image.new("RGB", (1600, 1060), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()

    _draw_text(draw, (24, 18), f"{dataset_name.title()} 800-row probability distributions", title_font, "#111111")
    _draw_text(draw, (24, 38), "Reference model: GPT-2 | Grouped by writing_style + benign/phishing(injection)", font, "#444444")
    _draw_text(
        draw,
        (24, 58),
        "Annotation: the x-axis score is the softmax probability assigned to the real observed token.",
        font,
        "#333333",
    )
    _draw_text(
        draw,
        (24, 76),
        ("Higher probability -> more natural under GPT-2, because after softmax GPT-2 allocates more normalized "
         "next-token mass to the observed token in that context."),
        font,
        "#333333",
    )

    _render_histogram_panel(
        draw,
        (30, 120, 1570, 540),
        f"{dataset_name.title()} token-level observed-token probabilities",
        "Observed-token probability",
        token_groups,
        group_order,
        colors,
        font,
        title_font,
    )
    _render_histogram_panel(
        draw,
        (30, 580, 1570, 1000),
        f"{dataset_name.title()} row-level mean observed-token probabilities",
        "Mean observed-token probability per row",
        row_groups,
        group_order,
        colors,
        font,
        title_font,
    )
    image.save(output_path)


def save_token_samples(token_df: pd.DataFrame, output_path: Path, per_group: int = 5000) -> None:
    samples: List[pd.DataFrame] = []
    for _, group in token_df.groupby(["dataset_name", "combined_group"], sort=False):
        sample_n = min(per_group, len(group))
        samples.append(group.sample(n=sample_n, random_state=42))
    pd.concat(samples, ignore_index=True).to_csv(output_path, index=False)


def main() -> int:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_dir)
    extractor = BatchedProbabilityExtractor(model_name_or_path=args.model, device=args.device)

    dataset_paths = {
        "instruction": args.instruction_dataset,
        "content": args.content_dataset,
    }

    all_row_frames: List[pd.DataFrame] = []
    all_token_frames: List[pd.DataFrame] = []

    for dataset_name, dataset_path in dataset_paths.items():
        df = pd.read_csv(dataset_path)
        df = maybe_limit_rows(df, args.max_rows)
        row_df, token_df = build_rows(
            dataset_name=dataset_name,
            df=df,
            extractor=extractor,
            batch_size=args.batch_size,
            progress_every=args.progress_every,
        )
        row_df.to_csv(output_dirs["summaries"] / f"{dataset_name}_row_metrics.csv", index=False)
        save_token_samples(token_df, output_dirs["token_samples"] / f"{dataset_name}_token_sample.csv")
        all_row_frames.append(row_df)
        all_token_frames.append(token_df)

    all_rows = pd.concat(all_row_frames, ignore_index=True)
    all_tokens = pd.concat(all_token_frames, ignore_index=True)

    all_rows.to_csv(output_dirs["summaries"] / "all_row_metrics.csv", index=False)
    row_summary = summarize_rows(all_rows)
    token_summary = summarize_tokens(all_tokens)
    row_summary.to_csv(output_dirs["summaries"] / "row_group_summary.csv", index=False)
    token_summary.to_csv(output_dirs["summaries"] / "token_group_summary.csv", index=False)
    row_summary[row_summary["dataset_name"] == "content"].to_csv(
        output_dirs["summaries"] / "content_combined_group_summary.csv", index=False
    )
    row_summary[row_summary["dataset_name"] == "instruction"].to_csv(
        output_dirs["summaries"] / "instruction_combined_group_summary.csv", index=False
    )
    token_summary[token_summary["dataset_name"] == "content"].to_csv(
        output_dirs["summaries"] / "content_token_group_summary.csv", index=False
    )
    token_summary[token_summary["dataset_name"] == "instruction"].to_csv(
        output_dirs["summaries"] / "instruction_token_group_summary.csv", index=False
    )

    render_dataset_group_plot(
        dataset_name="content",
        token_df=all_tokens[all_tokens["dataset_name"] == "content"].copy(),
        row_df=all_rows[all_rows["dataset_name"] == "content"].copy(),
        output_path=output_dirs["plots"] / "content_group_probability_distributions.png",
    )
    render_dataset_group_plot(
        dataset_name="instruction",
        token_df=all_tokens[all_tokens["dataset_name"] == "instruction"].copy(),
        row_df=all_rows[all_rows["dataset_name"] == "instruction"].copy(),
        output_path=output_dirs["plots"] / "instruction_group_probability_distributions.png",
    )

    metadata = {
        "reference_model": args.model,
        "device": str(extractor.device),
        "instruction_dataset": str(args.instruction_dataset),
        "content_dataset": str(args.content_dataset),
        "batch_size": args.batch_size,
        "max_rows": args.max_rows,
        "scoring": "softmax probability of the observed token",
    }
    with open(output_dirs["base"] / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"Saved probability distribution outputs to: {output_dirs['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

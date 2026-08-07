"""
Render a static PNG dashboard from a GLTR JSON result.

The PNG includes:
1. colored tokens using the original GLTR rank buckets
2. a rank-bucket distribution bar chart
3. a frac(p) histogram
4. a top-10 entropy histogram
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1800
MARGIN = 40
GAP = 24
TOKEN_PANEL_MIN_HEIGHT = 340
PANEL_BG = "#fffdf8"
PANEL_BORDER = "#ddd3c7"
PAGE_BG_TOP = "#f7f1e8"
PAGE_BG_BOTTOM = "#efe6da"
TEXT = "#1f1b16"
MUTED = "#6e665f"
TRACK = "#efe8dc"

COLORS = {
    "top_10": "#ADFF80",
    "top_100": "#FFEA80",
    "top_1000": "#FF9280",
    ">1000": "#E5B0FF",
    "unresolved": "#D8D8D8",
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


FONT_TITLE = load_font(40, bold=True)
FONT_SUB = load_font(20, bold=False)
FONT_SECTION = load_font(28, bold=True)
FONT_BODY = load_font(22, bold=False)
FONT_SMALL = load_font(18, bold=False)
FONT_STAT = load_font(30, bold=True)
FONT_TINY = load_font(16, bold=False)
FONT_META = load_font(18, bold=True)


def token_to_display(token: str) -> Tuple[int, bool, str]:
    out = token
    newline_count = 0
    while out.startswith("\u010A"):
        newline_count += 1
        out = out[1:]
    leading_space = False
    while out.startswith("\u0120"):
        leading_space = True
        out = out[1:]
    return newline_count, leading_space, out


def fmt_num(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.{digits}f}"
    return f"{value:.3e}"


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_round_panel(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=24, fill=PANEL_BG, outline=PANEL_BORDER, width=2)


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        w, _ = text_size(draw, trial, font)
        if w <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def histogram_counts(values: Sequence[float], bins: int, extent: Optional[Tuple[float, float]] = None) -> Tuple[List[int], float, float]:
    if not values:
        lo, hi = extent if extent else (0.0, 1.0)
        return [0] * bins, lo, hi
    if extent is None:
        lo = min(values)
        hi = max(values)
        if math.isclose(lo, hi):
            hi = lo + 1.0
    else:
        lo, hi = extent
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        if value <= lo:
            idx = 0
        elif value >= hi:
            idx = bins - 1
        else:
            idx = int((value - lo) / width)
            idx = max(0, min(bins - 1, idx))
        counts[idx] += 1
    return counts, lo, hi


def draw_histogram(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    values: Sequence[float],
    bins: int,
    color: str,
    extent: Optional[Tuple[float, float]] = None,
) -> None:
    x0, y0, x1, y1 = box
    draw.text((x0, y0), title, fill=TEXT, font=FONT_SECTION)
    plot_x0 = x0
    plot_y0 = y0 + 44
    plot_x1 = x1
    plot_y1 = y1 - 30

    counts, lo, hi = histogram_counts(values, bins, extent)
    max_count = max(counts) if counts else 1
    if max_count == 0:
        max_count = 1

    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=PANEL_BORDER, width=2)
    draw.line((plot_x0, plot_y0, plot_x0, plot_y1), fill=PANEL_BORDER, width=2)

    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0
    bar_gap = 6
    bar_w = max(8, int((plot_w - (bins - 1) * bar_gap) / bins))

    for i, count in enumerate(counts):
        left = plot_x0 + i * (bar_w + bar_gap)
        right = left + bar_w
        bar_h = 0 if max_count == 0 else int((count / max_count) * (plot_h - 10))
        top = plot_y1 - bar_h
        draw.rounded_rectangle((left, top, right, plot_y1), radius=6, fill=color, outline=None)

    draw.text((plot_x0, plot_y1 + 6), f"{lo:.2f}", fill=MUTED, font=FONT_TINY)
    hi_text = f"{hi:.2f}"
    hi_w, _ = text_size(draw, hi_text, FONT_TINY)
    draw.text((plot_x1 - hi_w, plot_y1 + 6), hi_text, fill=MUTED, font=FONT_TINY)
    max_text = str(max_count)
    max_w, max_h = text_size(draw, max_text, FONT_TINY)
    draw.text((plot_x0 - max_w - 8, plot_y0), max_text, fill=MUTED, font=FONT_TINY)


def draw_bucket_bars(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fractions: Dict[str, float],
) -> None:
    x0, y0, x1, y1 = box
    draw.text((x0, y0), "Rank Bucket Distribution", fill=TEXT, font=FONT_SECTION)
    labels = ["top_10", "top_100", "top_1000", ">1000"]
    row_y = y0 + 52
    row_gap = 30
    track_x0 = x0 + 160
    track_x1 = x1 - 80
    for idx, label in enumerate(labels):
        y = row_y + idx * row_gap
        draw.text((x0, y - 4), label, fill=MUTED, font=FONT_SMALL)
        draw.rounded_rectangle((track_x0, y, track_x1, y + 18), radius=9, fill=TRACK)
        frac = fractions.get(label, 0.0)
        fill_w = int((track_x1 - track_x0) * frac)
        draw.rounded_rectangle((track_x0, y, track_x0 + fill_w, y + 18), radius=9, fill=COLORS[label])
        pct = f"{frac * 100:.1f}%"
        draw.text((track_x1 + 12, y - 4), pct, fill=TEXT, font=FONT_SMALL)


def draw_metadata_chips(
    draw: ImageDraw.ImageDraw,
    metadata: Dict[str, Any],
    x0: int,
    y0: int,
    x1: int,
) -> int:
    items = []
    for key in [
        "dataset_name",
        "class_type",
        "ground_truth_writing",
        "predicted_writing",
        "pred_machine_prob",
        "prediction_correct",
    ]:
        value = metadata.get(key)
        if value is None or value == "":
            continue
        if key == "dataset_name":
            label = f"Dataset: {value}"
        elif key == "class_type":
            label = f"Class: {value}"
        elif key == "ground_truth_writing":
            label = f"Ground Truth: {value}"
        elif key == "predicted_writing":
            label = f"GLTR Prediction: {value}"
        elif key == "prediction_correct":
            label = f"Case: {value}"
        else:
            label = f"P(machine): {float(value):.4f}"
        items.append(label)

    if not items:
        return y0

    cursor_x = x0
    cursor_y = y0
    line_h = 34
    for item in items:
        text_w, text_h = text_size(draw, item, FONT_META)
        chip_w = text_w + 28
        chip_h = 28
        if cursor_x + chip_w > x1:
            cursor_x = x0
            cursor_y += line_h
        draw.rounded_rectangle(
            (cursor_x, cursor_y, cursor_x + chip_w, cursor_y + chip_h),
            radius=14,
            fill="#f2eadf",
            outline=PANEL_BORDER,
        )
        draw.text((cursor_x + 14, cursor_y + 5), item, fill=TEXT, font=FONT_META)
        cursor_x += chip_w + 10

    return cursor_y + line_h


def build_image(data: Dict[str, Any]) -> Image.Image:
    summary = data["summary"]
    token_stats = data["token_stats"]
    metadata = data.get("visualization_metadata", {})
    tokens = [stat["token"] for stat in token_stats]
    frac_values = [stat["frac_of_top1"] for stat in token_stats if stat["frac_of_top1"] is not None]
    entropy_values = [stat["top10_entropy"] for stat in token_stats if stat["top10_entropy"] is not None]

    tmp = Image.new("RGB", (WIDTH, 1000), "white")
    draw = ImageDraw.Draw(tmp)

    token_lines: List[List[Tuple[str, str]]] = []
    current_line: List[Tuple[str, str]] = []
    available_w = WIDTH - 2 * MARGIN - 40
    current_w = 0
    line_h = 38

    for stat in token_stats:
        newline_count, leading_space, token_text = token_to_display(stat["token"])
        display = token_text or " "
        if newline_count:
            if current_line:
                token_lines.append(current_line)
                current_line = []
                current_w = 0
            for _ in range(newline_count - 1):
                token_lines.append([])
        if leading_space:
            space_w, _ = text_size(draw, " ", FONT_BODY)
            current_w += space_w

        token_w, _ = text_size(draw, display, FONT_BODY)
        if current_line and current_w + token_w > available_w:
            token_lines.append(current_line)
            current_line = []
            current_w = 0
        current_line.append((stat["rank_bucket"], stat["token"]))
        current_w += token_w + 10
    if current_line:
        token_lines.append(current_line)

    hero_box_h = 200 if metadata else 150
    token_panel_h = max(TOKEN_PANEL_MIN_HEIGHT, 100 + len(token_lines) * line_h)
    total_h = hero_box_h + 30 + token_panel_h + 420 + 360 + GAP * 3

    img = Image.new("RGB", (WIDTH, total_h), PAGE_BG_BOTTOM)
    draw = ImageDraw.Draw(img)

    for y in range(total_h):
        ratio = y / max(1, total_h - 1)
        r1, g1, b1 = ImageColor(PAGE_BG_TOP)
        r2, g2, b2 = ImageColor(PAGE_BG_BOTTOM)
        r = int(r1 + (r2 - r1) * ratio)
        g = int(g1 + (g2 - g1) * ratio)
        b = int(b1 + (b2 - b1) * ratio)
        draw.line((0, y, WIDTH, y), fill=(r, g, b))

    hero_box = (MARGIN, MARGIN, WIDTH - MARGIN, MARGIN + hero_box_h - 10)
    draw_round_panel(draw, hero_box)
    draw.text((MARGIN + 24, MARGIN + 20), "GLTR PNG Visualization", fill=TEXT, font=FONT_TITLE)
    subtitle = (
        "Static rendering of the local GPT-2 GLTR result. Tokens are colored by the rank bucket "
        "of the observed token in the model's next-token distribution."
    )
    for i, line in enumerate(wrap_text(draw, subtitle, FONT_SUB, WIDTH - 2 * MARGIN - 48)):
        draw.text((MARGIN + 24, MARGIN + 74 + i * 26), line, fill=MUTED, font=FONT_SUB)
    if metadata:
        draw_metadata_chips(draw, metadata, MARGIN + 24, MARGIN + 128, WIDTH - MARGIN - 24)

    token_box_top = hero_box[3] + 20
    token_box = (MARGIN, token_box_top, WIDTH - MARGIN, token_box_top + token_panel_h)
    draw_round_panel(draw, token_box)
    draw.text((token_box[0] + 20, token_box[1] + 18), "Colored Tokens", fill=TEXT, font=FONT_SECTION)

    legend_y = token_box[1] + 60
    legend_items = [("top_10", "top-10"), ("top_100", "top-100"), ("top_1000", "top-1000"), (">1000", ">1000")]
    legend_x = token_box[0] + 20
    for key, label in legend_items:
        draw.rounded_rectangle((legend_x, legend_y, legend_x + 18, legend_y + 18), radius=4, fill=COLORS[key])
        draw.text((legend_x + 28, legend_y - 2), label, fill=MUTED, font=FONT_SMALL)
        legend_x += 170

    x = token_box[0] + 20
    y = token_box[1] + 104
    for line in token_lines:
        x = token_box[0] + 20
        for bucket, raw_token in line:
            newline_count, leading_space, text = token_to_display(raw_token)
            if leading_space:
                space_w, _ = text_size(draw, " ", FONT_BODY)
                x += space_w
            text = text or " "
            tw, th = text_size(draw, text, FONT_BODY)
            draw.rounded_rectangle((x - 2, y - 2, x + tw + 4, y + th + 4), radius=6, fill=COLORS.get(bucket, COLORS["unresolved"]))
            draw.text((x, y), text, fill=TEXT, font=FONT_BODY)
            x += tw + 8
        y += line_h

    stats_top = token_box[3] + GAP
    left_w = (WIDTH - 2 * MARGIN - GAP) // 2
    right_w = WIDTH - 2 * MARGIN - GAP - left_w
    left_box = (MARGIN, stats_top, MARGIN + left_w, stats_top + 400)
    right_box = (MARGIN + left_w + GAP, stats_top, WIDTH - MARGIN, stats_top + 400)
    draw_round_panel(draw, left_box)
    draw_round_panel(draw, right_box)

    draw_bucket_bars(draw, (left_box[0] + 20, left_box[1] + 18, left_box[2] - 20, left_box[1] + 180), summary["bucket_fractions"])

    stat_y = left_box[1] + 210
    stat_items = [
        ("Scored Tokens", f"{summary['scored_tokens']} / {summary['total_tokens']}"),
        ("Mean Rank", fmt_num(summary["mean_rank"], 3)),
        ("Median Rank", fmt_num(summary["median_rank"], 3)),
        ("Mean Top-10 Entropy", fmt_num(summary["mean_top10_entropy"], 4)),
    ]
    for i, (label, value) in enumerate(stat_items):
        sx = left_box[0] + 20 + (i % 2) * ((left_w - 60) // 2 + 20)
        sy = stat_y + (i // 2) * 90
        card = (sx, sy, sx + (left_w - 80) // 2, sy + 70)
        draw.rounded_rectangle(card, radius=16, fill="#f6f1e8", outline=PANEL_BORDER)
        draw.text((card[0] + 14, card[1] + 10), label, fill=MUTED, font=FONT_TINY)
        draw.text((card[0] + 14, card[1] + 32), value, fill=TEXT, font=FONT_STAT)

    draw_histogram(
        draw,
        (right_box[0] + 20, right_box[1] + 18, right_box[2] - 20, right_box[1] + 180),
        "frac(p) Histogram",
        frac_values,
        bins=10,
        color="#98b7d9",
        extent=(0.0, 1.0),
    )
    draw_histogram(
        draw,
        (right_box[0] + 20, right_box[1] + 210, right_box[2] - 20, right_box[1] + 372),
        "Top-10 Entropy Histogram",
        entropy_values,
        bins=8,
        color="#c9a227",
        extent=None,
    )

    footer_y = right_box[3] + GAP
    footer_box = (MARGIN, footer_y, WIDTH - MARGIN, footer_y + 110)
    draw_round_panel(draw, footer_box)
    footer = (
        "Color mapping follows the original GLTR palette: green (#ADFF80), yellow (#FFEA80), "
        "red (#FF9280), purple (#E5B0FF). Histograms mirror the original frac(p) and top-10 "
        "entropy summaries."
    )
    draw.text((footer_box[0] + 20, footer_box[1] + 18), "Notes", fill=TEXT, font=FONT_SECTION)
    for i, line in enumerate(wrap_text(draw, footer, FONT_SMALL, WIDTH - 2 * MARGIN - 40)):
        draw.text((footer_box[0] + 20, footer_box[1] + 56 + i * 22), line, fill=MUTED, font=FONT_SMALL)

    return img


def ImageColor(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def main() -> int:
    parser = argparse.ArgumentParser(description="Render GLTR JSON to a PNG dashboard.")
    parser.add_argument("--input-json", required=True, help="Path to gltr_result.json")
    parser.add_argument("--output-png", required=True, help="Path to the output PNG")
    args = parser.parse_args()

    input_path = Path(args.input_json)
    output_path = Path(args.output_png)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    image = build_image(data)
    image.save(output_path)
    print(f"PNG visualization written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

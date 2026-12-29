#!/usr/bin/env python3
"""Recompute and plot comparable losses for saved LeRobot diffusion checkpoints.

The original training run printed loss to stdout but did not persist it because
W&B was disabled.  This script therefore evaluates every numeric checkpoint on
the same deterministic subset of the training dataset.  The result is a
checkpoint comparison, not a reconstruction of the missing per-step log.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies import make_policy, make_pre_post_processors


DEFAULT_RUN_DIR = Path("/home/dong/my_ws/lerobot/outputs/train/diffusion_xlerobot")
DEFAULT_OUTPUT_DIR = Path(
    "/home/dong/my_ws/XLeRobot/outputs/training_analysis/diffusion_xlerobot"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260829)
    return parser.parse_args()


def discover_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints: list[tuple[int, Path]] = []
    for checkpoint_dir in checkpoints_dir.iterdir():
        if not checkpoint_dir.is_dir() or not checkpoint_dir.name.isdigit():
            continue
        model_dir = checkpoint_dir / "pretrained_model"
        if (model_dir / "model.safetensors").is_file():
            checkpoints.append((int(checkpoint_dir.name), model_dir))
    checkpoints.sort(key=lambda item: item[0])
    if not checkpoints:
        raise FileNotFoundError(f"No numeric checkpoints found under {checkpoints_dir}")
    return checkpoints


def select_shared_indices(dataset_size: int, num_samples: int) -> list[int]:
    if num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    sample_count = min(dataset_size, num_samples)
    return np.linspace(0, dataset_size - 1, sample_count).round().astype(int).tolist()


def evaluate_checkpoint(
    *,
    model_dir: Path,
    cfg: TrainPipelineConfig,
    dataset,
    indices: list[int],
    batch_size: int,
    seed: int,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int]]]:
    cfg.policy.pretrained_path = model_dir
    policy = make_policy(cfg.policy, ds_meta=dataset.meta).eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=str(model_dir),
    )

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    batch_rows: list[dict[str, float | int]] = []
    weighted_loss_sum = 0.0
    evaluated_samples = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            for camera_key in dataset.meta.camera_keys:
                if camera_key in batch and batch[camera_key].dtype == torch.uint8:
                    batch[camera_key] = batch[camera_key].to(dtype=torch.float32) / 255.0

            # Diffusion training loss samples noise and a timestep.  Reusing this
            # seed schedule gives every checkpoint exactly the same random draw.
            batch_seed = seed + batch_index
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)

            batch = preprocessor(batch)
            loss, _ = policy.forward(batch)
            loss_value = float(loss.item())
            current_batch_size = int(batch["action"].shape[0])
            weighted_loss_sum += loss_value * current_batch_size
            evaluated_samples += current_batch_size
            batch_rows.append(
                {
                    "batch_index": batch_index,
                    "batch_size": current_batch_size,
                    "seed": batch_seed,
                    "loss": loss_value,
                }
            )

    batch_losses = np.asarray([row["loss"] for row in batch_rows], dtype=np.float64)
    mean_loss = weighted_loss_sum / evaluated_samples
    batch_std = float(batch_losses.std(ddof=1)) if len(batch_losses) > 1 else 0.0
    batch_sem = batch_std / math.sqrt(len(batch_losses)) if batch_losses.size else 0.0
    summary: dict[str, float | int | str] = {
        "checkpoint_step": int(model_dir.parent.name),
        "mean_loss": mean_loss,
        "batch_std": batch_std,
        "batch_sem": batch_sem,
        "ci95_half_width": 1.96 * batch_sem,
        "num_samples": evaluated_samples,
        "num_batches": len(batch_rows),
        "batch_size": batch_size,
        "seed": seed,
        "checkpoint_path": str(model_dir),
    }

    del preprocessor, policy, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, batch_rows


def save_results(
    summaries: list[dict[str, float | int | str]],
    raw_rows: list[dict[str, float | int | str]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = output_dir / "checkpoint_loss_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    raw_csv = output_dir / "checkpoint_loss_batches.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    with (output_dir / "checkpoint_loss_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2, ensure_ascii=False)


def plot_results(summaries: list[dict[str, float | int | str]], output_dir: Path) -> None:
    steps = np.asarray([row["checkpoint_step"] for row in summaries], dtype=np.int64)
    losses = np.asarray([row["mean_loss"] for row in summaries], dtype=np.float64)
    ci95 = np.asarray([row["ci95_half_width"] for row in summaries], dtype=np.float64)

    width, height = 1800, 1050
    plot_left, plot_top, plot_right, plot_bottom = 180, 190, 1720, 800
    blue = "#2563EB"
    navy = "#0F172A"
    slate = "#475569"
    grid = "#E2E8F0"
    font_dir = Path("/usr/share/fonts/truetype/dejavu")

    def font(size: int, bold: bool = False):
        filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(font_dir / filename), size=size)

    y_max = max(float(np.max(losses + ci95)) * 1.25, 1e-6)
    if len(steps) == 1:
        x_positions = np.asarray([(plot_left + plot_right) / 2])
    else:
        x_positions = np.linspace(plot_left + 90, plot_right - 90, len(steps))

    def y_position(value: float) -> float:
        return plot_bottom - value / y_max * (plot_bottom - plot_top)

    y_positions = np.asarray([y_position(float(value)) for value in losses])
    upper_positions = np.asarray([y_position(float(value + err)) for value, err in zip(losses, ci95)])
    lower_positions = np.asarray(
        [y_position(max(0.0, float(value - err))) for value, err in zip(losses, ci95)]
    )

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    draw.text((plot_left, 55), "Diffusion Policy Checkpoint Loss", fill=navy, font=font(46, True))
    draw.text(
        (plot_left, 118),
        "Recomputed on a fixed shared subset (lower is better)",
        fill=slate,
        font=font(23),
    )

    tick_count = 6
    for tick_index in range(tick_count):
        value = y_max * tick_index / (tick_count - 1)
        y = y_position(value)
        draw.line((plot_left, y, plot_right, y), fill=grid, width=2)
        label = f"{value:.3f}"
        bbox = draw.textbbox((0, 0), label, font=font(20))
        draw.text(
            (plot_left - 22 - (bbox[2] - bbox[0]), y - (bbox[3] - bbox[1]) / 2),
            label,
            fill=slate,
            font=font(20),
        )

    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=navy, width=3)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=navy, width=3)

    band_points = list(zip(x_positions, upper_positions, strict=True)) + list(
        zip(x_positions[::-1], lower_positions[::-1], strict=True)
    )
    if len(band_points) >= 3:
        draw.polygon(band_points, fill=(37, 99, 235, 30))
    if len(x_positions) > 1:
        draw.line(list(zip(x_positions, y_positions, strict=True)), fill=blue, width=7, joint="curve")

    for x, y, upper_y, lower_y, step, loss in zip(
        x_positions, y_positions, upper_positions, lower_positions, steps, losses, strict=True
    ):
        draw.line((x, upper_y, x, lower_y), fill=blue, width=4)
        draw.line((x - 14, upper_y, x + 14, upper_y), fill=blue, width=4)
        draw.line((x - 14, lower_y, x + 14, lower_y), fill=blue, width=4)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=blue, outline="white", width=4)

        value_label = f"{loss:.5f}"
        bbox = draw.textbbox((0, 0), value_label, font=font(22, True))
        draw.text(
            (x - (bbox[2] - bbox[0]) / 2, upper_y - 48),
            value_label,
            fill=navy,
            font=font(22, True),
        )
        step_label = f"{step:,}"
        bbox = draw.textbbox((0, 0), step_label, font=font(21))
        draw.text(
            (x - (bbox[2] - bbox[0]) / 2, plot_bottom + 22),
            step_label,
            fill=navy,
            font=font(21),
        )

    x_label = "Training step"
    bbox = draw.textbbox((0, 0), x_label, font=font(24, True))
    draw.text(
        ((plot_left + plot_right - (bbox[2] - bbox[0])) / 2, plot_bottom + 75),
        x_label,
        fill=navy,
        font=font(24, True),
    )

    y_label = "Diffusion denoising MSE"
    y_label_layer = Image.new("RGBA", (500, 60), (255, 255, 255, 0))
    y_label_draw = ImageDraw.Draw(y_label_layer)
    y_label_draw.text((0, 0), y_label, fill=navy, font=font(24, True))
    y_label_layer = y_label_layer.rotate(90, expand=True)
    image.paste(y_label_layer, (30, 310), y_label_layer)

    note = (
        f"Method: {int(summaries[0]['num_samples'])} evenly spaced dataset frames, "
        "shared diffusion noise/timestep seeds, eval mode.  "
        "Error bars: 95% CI across batch means."
    )
    caveat = "Important: checkpoint losses were recomputed because the original stdout loss log was not saved."
    draw.rounded_rectangle((plot_left, 925, plot_right, 1015), radius=15, fill="#F8FAFC", outline=grid)
    draw.text((plot_left + 24, 944), note, fill=slate, font=font(18))
    draw.text((plot_left + 24, 980), caveat, fill="#9A3412", font=font(18, True))
    image.save(output_dir / "checkpoint_loss_curve.png", format="PNG", optimize=True)

    # Also emit a compact vector version so the plot remains sharp in papers/slides.
    svg_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(x_positions, y_positions, strict=True))
    svg_grid = []
    svg_ticks = []
    for tick_index in range(tick_count):
        value = y_max * tick_index / (tick_count - 1)
        y = y_position(value)
        svg_grid.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" '
            f'stroke="{grid}" stroke-width="2"/>'
        )
        svg_ticks.append(
            f'<text x="{plot_left - 22}" y="{y + 7:.1f}" text-anchor="end" '
            f'font-size="20" fill="{slate}">{value:.3f}</text>'
        )
    svg_marks = []
    for x, y, upper_y, lower_y, step, loss in zip(
        x_positions, y_positions, upper_positions, lower_positions, steps, losses, strict=True
    ):
        svg_marks.append(
            f'<line x1="{x:.1f}" y1="{upper_y:.1f}" x2="{x:.1f}" y2="{lower_y:.1f}" '
            f'stroke="{blue}" stroke-width="4"/>'
            f'<line x1="{x - 14:.1f}" y1="{upper_y:.1f}" x2="{x + 14:.1f}" y2="{upper_y:.1f}" '
            f'stroke="{blue}" stroke-width="4"/>'
            f'<line x1="{x - 14:.1f}" y1="{lower_y:.1f}" x2="{x + 14:.1f}" y2="{lower_y:.1f}" '
            f'stroke="{blue}" stroke-width="4"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{blue}" stroke="white" stroke-width="4"/>'
            f'<text x="{x:.1f}" y="{upper_y - 20:.1f}" text-anchor="middle" font-size="22" '
            f'font-weight="700" fill="{navy}">{loss:.5f}</text>'
            f'<text x="{x:.1f}" y="{plot_bottom + 48}" text-anchor="middle" font-size="21" '
            f'fill="{navy}">{step:,}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<g font-family="DejaVu Sans, sans-serif">
<text x="{plot_left}" y="90" font-size="46" font-weight="700" fill="{navy}">Diffusion Policy Checkpoint Loss</text>
<text x="{plot_left}" y="135" font-size="23" fill="{slate}">Recomputed on a fixed shared subset (lower is better)</text>
{''.join(svg_grid)}{''.join(svg_ticks)}
<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}" stroke="{navy}" stroke-width="3"/>
<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="{navy}" stroke-width="3"/>
<polyline points="{svg_points}" fill="none" stroke="{blue}" stroke-width="7" stroke-linejoin="round"/>
{''.join(svg_marks)}
<text x="{(plot_left + plot_right) / 2}" y="895" text-anchor="middle" font-size="24" font-weight="700" fill="{navy}">Training step</text>
<text x="55" y="{(plot_top + plot_bottom) / 2}" text-anchor="middle" font-size="24" font-weight="700" fill="{navy}" transform="rotate(-90 55 {(plot_top + plot_bottom) / 2})">Diffusion denoising MSE</text>
<rect x="{plot_left}" y="925" width="{plot_right - plot_left}" height="90" rx="15" fill="#F8FAFC" stroke="{grid}"/>
<text x="{plot_left + 24}" y="970" font-size="18" fill="{slate}">{escape(note)}</text>
<text x="{plot_left + 24}" y="1002" font-size="18" font-weight="700" fill="#9A3412">{escape(caveat)}</text>
</g></svg>'''
    (output_dir / "checkpoint_loss_curve.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    args = parse_args()
    checkpoints = discover_checkpoints(args.run_dir)
    cfg = TrainPipelineConfig.from_pretrained(checkpoints[0][1])
    dataset = make_dataset(cfg)
    indices = select_shared_indices(len(dataset), args.num_samples)

    summaries: list[dict[str, float | int | str]] = []
    raw_rows: list[dict[str, float | int | str]] = []
    for step, model_dir in checkpoints:
        print(f"Evaluating checkpoint {step:,}: {model_dir}", flush=True)
        summary, batch_rows = evaluate_checkpoint(
            model_dir=model_dir,
            cfg=cfg,
            dataset=dataset,
            indices=indices,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        summaries.append(summary)
        raw_rows.extend({"checkpoint_step": step, **row} for row in batch_rows)
        print(
            f"  loss={summary['mean_loss']:.6f} "
            f"+/- {summary['ci95_half_width']:.6f} (95% batch CI)",
            flush=True,
        )

    save_results(summaries, raw_rows, args.output_dir)
    plot_results(summaries, args.output_dir)
    print(f"Saved analysis to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

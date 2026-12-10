"""Build a comparison plot of the ball run vs the previous (pre-ball-placement-fix)
stage2 run, plus a smoothed trend over global iteration.

Reads the two CSVs produced by scripts/inspect_tb.py and writes a multi-panel
PNG to /tmp/run_ball_analysis.png (and the repo root as
ball_run_analysis.png).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(csv_path: Path) -> dict[str, tuple[list[int], list[float]]]:
    out: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            out[row["tag"]][0].append(int(row["step"]))
            out[row["tag"]][1].append(float(row["value"]))
    return out


def smooth(xs, ys, window=50):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(ys) == 0:
        return xs, ys
    if len(ys) <= window:
        return xs, ys
    k = np.ones(window) / window
    y_s = np.convolve(ys, k, mode="valid")
    # align x to the center of each window
    x_s = xs[window - 1:]
    return x_s, y_s


def main():
    ball = load(Path("/tmp/run_ball.csv"))
    prev = load(Path("/tmp/run_prev.csv"))

    panels = [
        ("Train/mean_reward", "Mean reward", True),
        ("Train/mean_episode_length", "Mean episode length", False),
        ("Metrics/motion/kick_success_rate", "Kick success rate", False),
        ("Metrics/motion/expected_kick_success_rate",
         "Expected kick success rate", False),
        ("Metrics/motion/ball_velocity_dir_alignment_angle",
         "Ball velocity dir alignment (rad, lower=better)", False),
        ("Policy/mean_noise_std", "Policy mean noise std", False),
        ("Episode_Reward/target_point_contact", "Reward: target_point_contact", False),
        ("Episode_Reward/sideways_kick", "Reward: sideways_kick", False),
        ("Episode_Reward/ball_velocity_direction_alignment",
         "Reward: ball_velocity_direction_alignment", False),
        ("Episode_Reward/ball_speed_reward", "Reward: ball_speed_reward", False),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.4 * len(panels)),
                             sharex=True)
    for ax, (tag, label, _) in zip(axes, panels):
        if tag in prev:
            x, y = prev[tag]
            xs, ys = smooth(x, y, 50)
            ax.plot(x, y, color="0.7", lw=0.6, alpha=0.5)
            ax.plot(xs, ys, color="0.4", lw=1.4, label="prev (stage2_style001)")
        if tag in ball:
            x, y = ball[tag]
            xs, ys = smooth(x, y, 50)
            ax.plot(x, y, color="C0", lw=0.6, alpha=0.5)
            ax.plot(xs, ys, color="C0", lw=1.8, label="ball run")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7, framealpha=0.7)
        ax.axvline(8000, color="k", lw=0.6, ls="--", alpha=0.4)
    axes[-1].set_xlabel("global iteration")
    fig.suptitle("2026-08-09_13-02-36_style001_stage2_style001_ball  "
                 "(resumes from 2026-08-07_15-29-30 at iter 8000)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path("/home/liujiayi/HumanoidSoccer/ball_run_analysis.png")
    fig.savefig(out, dpi=120)
    print(f"saved -> {out}")
    fig.savefig("/tmp/run_ball_analysis.png", dpi=120)


if __name__ == "__main__":
    main()

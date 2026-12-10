"""Print numeric comparison: end-of-run windowed averages for the ball run vs the
previous stage2 run, plus trend within the ball run (first 300 vs last 300 iters).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(p: Path):
    d: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    with p.open() as f:
        for r in csv.DictReader(f):
            d[r["tag"]][0].append(int(r["step"]))
            d[r["tag"]][1].append(float(r["value"]))
    return d


def win(tag, data, lo, hi):
    if tag not in data:
        return None
    xs, ys = data[tag]
    sel = [(x, y) for x, y in zip(xs, ys) if lo <= x <= hi]
    if not sel:
        return None
    return float(np.mean([v for _, v in sel]))


tags = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Policy/mean_noise_std",
    "Loss/learning_rate",
    "Loss/value_function",
    "Loss/entropy",
    "Metrics/motion/kick_success_rate",
    "Metrics/motion/expected_kick_success_rate",
    "Metrics/motion/ball_velocity_dir_alignment_angle",
    "Metrics/motion/error_anchor_pos",
    "Metrics/motion/error_anchor_rot",
    "Metrics/motion/error_body_pos",
    "Metrics/motion/error_body_rot",
    "Metrics/motion/error_joint_pos",
    "Episode_Reward/target_point_contact",
    "Episode_Reward/target_point_proximity",
    "Episode_Reward/sideways_kick",
    "Episode_Reward/ball_velocity_direction_alignment",
    "Episode_Reward/ball_speed_reward",
    "Episode_Reward/foot_distance",
    "Episode_Termination/time_out",
    "Episode_Termination/anchor_pos_z",
    "Episode_Termination/ee_body_pos",
]

ball = load(Path("/tmp/run_ball.csv"))
prev = load(Path("/tmp/run_prev.csv"))

print(f"{'tag':<55}{'prev_end':>12}{'ball_start':>12}{'ball_end':>12}{'Δ_ball':>10}")
print("=" * 101)
for t in tags:
    pe = win(t, prev, 5800, 7995)        # last ~200 iters of prev run
    bs = win(t, ball, 8000, 8200)        # first ~200 iters of ball run
    be = win(t, ball, 10800, 10995)      # last ~200 iters of ball run
    if pe is None and bs is None and be is None:
        continue
    pe_s = f"{pe:.4g}" if pe is not None else "-"
    bs_s = f"{bs:.4g}" if bs is not None else "-"
    be_s = f"{be:.4g}" if be is not None else "-"
    delta = f"{be - bs:+.4g}" if (be is not None and bs is not None) else "-"
    print(f"{t:<55}{pe_s:>12}{bs_s:>12}{be_s:>12}{delta:>10}")

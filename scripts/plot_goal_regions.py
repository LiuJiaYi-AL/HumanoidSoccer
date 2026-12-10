"""Visualize the 6 keeper catch windows, aim centers, and sampled feed points.

Plots the goal-mouth front view (lateral y × height z) for the ``train``
(replay) windows. Sampled points default to the six commanded centers
(the kicker's aim). Forbidden gaps the replay pipeline drops are hatched.

Run:
    python scripts/plot_goal_regions.py
    python scripts/plot_goal_regions.py --region_set eval --num_samples 2000
    python scripts/plot_goal_regions.py --out goal_regions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # change to TkAgg if you want an interactive window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
from mujoco_soccer.goal_regions import (  # noqa: E402
    AIM_CENTERS_YZ,
    CHEST_Y_GAP,
    CHEST_Z,
    GOALKEEPER_GOAL_REGIONS,
    KEEPER_CATCH_SIDE,
    STYLE_NAMES,
    Y_LIMIT,
    Z_LIMIT,
    sample_goal_local_xyz,
)


def _draw_forbidden(ax: plt.Axes) -> None:
    ax.add_patch(
        Rectangle(
            (-CHEST_Y_GAP, CHEST_Z[0]),
            2.0 * CHEST_Y_GAP,
            CHEST_Z[1] - CHEST_Z[0],
            fill=True,
            facecolor="0.4",
            alpha=0.25,
            hatch="///",
            edgecolor="0.2",
            linewidth=1.0,
            label="forbidden chest",
        )
    )
    ax.axhline(Z_LIMIT[0], color="0.3", linestyle="--", linewidth=0.8)
    ax.axhline(Z_LIMIT[1], color="0.3", linestyle="--", linewidth=0.8)
    ax.axvline(-Y_LIMIT, color="0.3", linestyle="--", linewidth=0.8)
    ax.axvline(Y_LIMIT, color="0.3", linestyle="--", linewidth=0.8)
    ax.text(0.0, 0.04, "z < 0.1 too low", ha="center", va="bottom", fontsize=7, color="0.25")
    ax.text(0.0, 1.82, "z > 1.8 too high", ha="center", va="bottom", fontsize=7, color="0.25")
    ax.text(Y_LIMIT + 0.02, 1.0, "|y| > 1.5 too wide", ha="left", va="center", fontsize=7, color="0.25", rotation=90)


def plot_region_set(region_set: str, num_samples: int, jitter_scale: float, ax: plt.Axes) -> None:
    regions = GOALKEEPER_GOAL_REGIONS[region_set]
    colors = plt.cm.tab10(np.linspace(0, 1, len(regions)))
    rng = np.random.default_rng(0)
    _draw_forbidden(ax)
    for rid, (y_min, y_max, z_min, z_max) in regions.items():
        rect = Rectangle(
            (y_min, z_min), y_max - y_min, z_max - z_min,
            fill=True, facecolor=colors[rid], alpha=0.18,
            edgecolor=colors[rid], linewidth=1.5,
        )
        ax.add_patch(rect)
        name = STYLE_NAMES[rid]
        side = KEEPER_CATCH_SIDE[rid]
        ax.text(
            (y_min + y_max) / 2, z_max + 0.05,
            f"R{rid} {name}\n({side})",
            ha="center", va="bottom", fontsize=7, color=colors[rid],
        )
        ys = []
        zs = []
        for _ in range(num_samples):
            xyz, _ = sample_goal_local_xyz(
                goal_x=0.1,
                region_set=region_set,
                rng=rng,
                region=rid,
                jitter_scale=jitter_scale,
            )
            ys.append(xyz[1])
            zs.append(xyz[2])
        ax.scatter(ys, zs, s=4, color=colors[rid], alpha=0.45, label=f"R{rid} {name}")
        cy, cz = AIM_CENTERS_YZ[rid]
        ax.scatter([cy], [cz], s=60, marker="*", color=colors[rid], edgecolors="k", linewidths=0.4, zorder=5)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(0.0, 2.05)
    ax.set_xlabel("lateral y (m)  [keeper-local; -> kicker env x]")
    ax.set_ylabel("height z (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Keeper feed windows ({region_set}) — {num_samples} samples/style, "
        f"jitter={jitter_scale:g}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7, ncol=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot keeper catch windows + kicker aim samples.")
    parser.add_argument("--region_set", choices=("train", "eval", "both"), default="both")
    parser.add_argument("--num_samples", type=int, default=1000, help="Samples per region.")
    parser.add_argument("--jitter", type=float, default=0.0, help="Commanded-point jitter scale (0 = exact centers).")
    parser.add_argument("--out", type=Path, default=None, help="Save to this path instead of showing.")
    args = parser.parse_args()

    sets = ["train", "eval"] if args.region_set == "both" else [args.region_set]
    fig, axes = plt.subplots(1, len(sets), figsize=(7 * len(sets), 6), squeeze=False)
    for ax, rs in zip(axes[0], sets):
        plot_region_set(rs, args.num_samples, args.jitter, ax)
    fig.tight_layout()

    if args.out is not None:
        fig.savefig(args.out, dpi=150)
        print(f"[INFO] Saved {args.out}")
    else:
        try:
            plt.show()
        except Exception as exc:  # no display
            out = Path("goal_regions.png")
            fig.savefig(out, dpi=150)
            print(f"[INFO] No display; saved to {out} ({exc})")


if __name__ == "__main__":
    main()

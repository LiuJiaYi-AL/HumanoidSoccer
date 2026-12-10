"""Visualize ball placement vs foot strike point for each motion.

Reproduces the logic in commands_multi_motion_soccer.py:
  - _compute_kick_contact_positions (strike frame = lowest foot z during fast swing)
  - _compute_soccer_ball_positions (place ball at first_anchor + radius*direction,
    with arc_angle and curve_radius_offset randomization)

The raw npz is in robot-native body order (30 bodies); we identify the kicking
foot and the torso anchor by behavior (same approach as verify_contact_heuristic.py).

This answers: "Is the ball placement correct, and why does the kicker kick twice?"
"""
import math
import glob
import os
import numpy as np
import matplotlib.pyplot as plt

BALL_FORWARD_OFFSET = 0.15
ARC_ANGLE = math.pi / 9          # ±20 deg
RADIUS_OFFSET = (-0.25, 0.25)   # ±0.25 m
BALL_HEIGHT = 0.11               # SOCCER_BALL_RADIUS


def identify_kick_foot(bp, blv, kick_leg):
    """Pick the native body index that behaves like the kicking foot."""
    T, B, _ = bp.shape
    sxy = np.linalg.norm(blv[..., :2], axis=-1)
    feet = [i for i in range(B) if bp[:, i, 2].min() < 0.15]
    if not feet:
        return None
    # If kick_leg is known, prefer feet on that side by x-swing sign; else pick max speed.
    return max(feet, key=lambda i: sxy[:, i].max())


def identify_torso(bp):
    """Torso = highest mean z body."""
    T, B, _ = bp.shape
    return max(range(B), key=lambda i: bp[:, i, 2].mean())


def strike_frame(foot_pos, foot_vel):
    foot_z = foot_pos[:, 2]
    foot_speed_xy = np.linalg.norm(foot_vel[:, :2], axis=-1)
    if foot_speed_xy.max() <= 1e-6:
        return None
    fast_thresh = 0.5 * foot_speed_xy.max()
    fast_mask = foot_speed_xy > fast_thresh
    if not fast_mask.any():
        return None
    z_in_fast = np.where(fast_mask, foot_z, np.inf)
    best = int(np.argmin(z_in_fast))
    strike_xy = foot_pos[best, :2].copy()
    vxy = foot_vel[best, :2]
    vn = np.linalg.norm(vxy)
    if BALL_FORWARD_OFFSET > 0.0 and vn > 1e-6:
        strike_xy = strike_xy + BALL_FORWARD_OFFSET * (vxy / vn)
    return best, strike_xy


def ball_placement(first_anchor_xy, kick_contact_xy, arc_offset, radius_offset):
    radius_vec = kick_contact_xy - first_anchor_xy
    radius = float(np.linalg.norm(radius_vec))
    if radius < 1e-12:
        return first_anchor_xy.copy()
    base_angle = math.atan2(radius_vec[1], radius_vec[0])
    new_angle = base_angle + arc_offset
    direction = np.array([math.cos(new_angle), math.sin(new_angle)])
    radius = max(radius + radius_offset, 0.0)
    return first_anchor_xy + radius * direction


def main():
    files = sorted(glob.glob("motions/soccer-standard/*.npz")) + sorted(glob.glob("motions/soccer-stylized/*.npz"))

    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        bp = np.asarray(d["body_pos_w"])
        blv = np.asarray(d["body_lin_vel_w"])
        kick_leg = str(d["kick_leg"].item()).strip().lower() if "kick_leg" in d.files else "unknown"

        foot_idx = identify_kick_foot(bp, blv, kick_leg)
        if foot_idx is None:
            continue
        anchor_idx = identify_torso(bp)
        foot_pos = bp[:, foot_idx, :]
        foot_vel = blv[:, foot_idx, :]

        res = strike_frame(foot_pos, foot_vel)
        if res is None:
            continue
        best_frame, strike_xy = res
        first_anchor_xy = bp[0, anchor_idx, :2]

        ball_nominal = ball_placement(first_anchor_xy, strike_xy, 0.0, 0.0)
        err_nominal = np.linalg.norm(ball_nominal - strike_xy)

        worst = 0.0
        for a in np.linspace(-ARC_ANGLE, ARC_ANGLE, 9):
            for r in np.linspace(RADIUS_OFFSET[0], RADIUS_OFFSET[1], 9):
                b = ball_placement(first_anchor_xy, strike_xy, a, r)
                worst = max(worst, np.linalg.norm(b - strike_xy))

        rows.append((os.path.basename(f), kick_leg, best_frame, strike_xy, first_anchor_xy,
                     ball_nominal, err_nominal, worst))
        print(f"{os.path.basename(f):45s} leg={kick_leg:5s} strike_f={best_frame:3d} "
              f"strike=({strike_xy[0]:+.2f},{strike_xy[1]:+.2f}) "
              f"ball_nom=({ball_nominal[0]:+.2f},{ball_nominal[1]:+.2f}) "
              f"err_nom={err_nominal:.3f}m worst={worst:.3f}m")

    # Plot up to 4 motions
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    for ax, row in zip(axes, rows[:4]):
        name, leg, f0, strike_xy, anchor_xy, ball_nom, _, _ = row
        pts = []
        for a in np.linspace(-ARC_ANGLE, ARC_ANGLE, 25):
            for r in np.linspace(RADIUS_OFFSET[0], RADIUS_OFFSET[1], 25):
                pts.append(ball_placement(anchor_xy, strike_xy, a, r))
        pts = np.array(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=4, c="orange", alpha=0.4, label="ball placement envelope (arc+radius rand)")
        ax.scatter([strike_xy[0]], [strike_xy[1]], c="red", s=140, marker="X", label="foot strike point", zorder=5)
        ax.scatter([ball_nom[0]], [ball_nom[1]], c="blue", s=80, marker="o", label="ball nominal (no rand)", zorder=5)
        ax.scatter([anchor_xy[0]], [anchor_xy[1]], c="green", s=80, marker="s", label="first-frame anchor (torso)", zorder=5)
        ax.set_title(f"{name}  (leg={leg})")
        ax.set_xlabel("x (m, forward)")
        ax.set_ylabel("y (m, lateral)")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Ball placement vs foot strike point\norange = where ball may be placed; red X = where foot actually swings through")
    plt.tight_layout()
    out = "ball_placement_check.png"
    plt.savefig(out, dpi=120)
    print(f"\nSaved plot -> {out}")

    if rows:
        errs = [r[6] for r in rows]
        worsts = [r[7] for r in rows]
        print(f"\n=== Summary across {len(rows)} motions ===")
        print(f"Nominal placement error (arc=0, r=0): mean={np.mean(errs):.3f}m  max={np.max(errs):.3f}m")
        print(f"Worst-case placement error (full rand): mean={np.mean(worsts):.3f}m  max={np.max(worsts):.3f}m")
        print(f"  arc_angle = ±{math.degrees(ARC_ANGLE):.0f}°, radius_offset = ±{RADIUS_OFFSET[1]}m, ball_forward_offset = {BALL_FORWARD_OFFSET}m")


if __name__ == "__main__":
    main()

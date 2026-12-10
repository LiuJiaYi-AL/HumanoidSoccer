"""Verify the new _compute_kick_contact_positions heuristic by replicating it on
the raw motion data (robot-native body order). We map cfg.body_names -> native
indices by matching foot behavior, then run the new 'lowest-z during fast swing'
selection and print the resulting ball xy.
"""
import numpy as np
import torch

data = np.load("motions/soccer-stylized/football_stylized-001_right.npz", allow_pickle=True)
bp = np.asarray(data["body_pos_w"]); bv = np.asarray(data["body_lin_vel_w"])
T, B, _ = bp.shape
kick_leg = str(data["kick_leg"].item()).strip().lower()  # "right"

# cfg.body_names order (from env.yaml):
cfg_body_names = ["pelvis","left_hip_roll_link","left_knee_link","left_ankle_roll_link",
    "right_hip_roll_link","right_knee_link","right_ankle_roll_link","torso_link",
    "left_shoulder_roll_link","left_elbow_link","left_wrist_yaw_link",
    "right_shoulder_roll_link","right_elbow_link","right_wrist_yaw_link"]

# The raw npz is in robot-native order (30 bodies). The loader re-indexes via
# robot.find_bodies(cfg.body_names). We don't have the robot here, so identify the
# kicking foot by behavior: the body with the largest horizontal swing speed.
sxy = np.linalg.norm(bv[..., :2], axis=-1)
# feet = bodies with min_z < 0.15
feet = [i for i in range(B) if bp[:, i, 2].min() < 0.15]
kick_native = max(feet, key=lambda i: sxy[:, i].max())
print(f"kick_leg(meta)={kick_leg}  kick foot native body={kick_native} (max_sxy={sxy[:,kick_native].max():.3f})")

# Replicate new heuristic on the kicking foot (native index)
foot_pos = torch.from_numpy(bp[:, kick_native, :])
foot_vel = torch.from_numpy(bv[:, kick_native, :])
foot_z = foot_pos[:, 2]
foot_speed_xy = torch.norm(foot_vel[:, :2], dim=-1)
fast_thresh = 0.5 * float(foot_speed_xy.max())
fast_mask = foot_speed_xy > fast_thresh
z_in_fast = torch.where(fast_mask, foot_z, torch.full_like(foot_z, float("inf")))
best = int(z_in_fast.argmin())
print(f"new heuristic -> frame {best}, t={best/50.0:.3f}s, foot_z={foot_z[best]:.4f}, "
      f"foot_speed_xy={foot_speed_xy[best]:.4f}")
print(f"  foot_world xy = ({foot_pos[best,0]:+.4f}, {foot_pos[best,1]:+.4f})")

# anchor = torso. Identify torso as the highest-mean-z body (native).
anchor_native = max(range(B), key=lambda i: bp[:, i, 2].mean())
anchor0 = bp[0, anchor_native, :2]
print(f"  anchor(torso?) native={anchor_native} frame0 xy=({anchor0[0]:.4f},{anchor0[1]:.4f})")
fl = foot_pos[best, :2].numpy() - anchor0
print(f"  ball_local (foot - anchor0) = ({fl[0]:+.4f}, {fl[1]:+.4f})")

# Compare with old heuristic
reach_z = 0.22
reachable = np.nonzero(foot_z.numpy() <= reach_z)[0]
foot_speed_3d = torch.norm(foot_vel, dim=-1)
old_best = int(reachable[foot_speed_3d.numpy()[reachable].argmax()])
fl_old = foot_pos[old_best, :2].numpy() - anchor0
print(f"\nold heuristic -> frame {old_best}, foot_z={foot_z[old_best]:.4f}, s3d={foot_speed_3d[old_best]:.4f}")
print(f"  ball_local (old) = ({fl_old[0]:+.4f}, {fl_old[1]:+.4f})")
print(f"  delta (new - old) = ({fl[0]-fl_old[0]:+.4f}, {fl[1]-fl_old[1]:+.4f})  |new|={np.linalg.norm(fl-fl_old):.3f} m")

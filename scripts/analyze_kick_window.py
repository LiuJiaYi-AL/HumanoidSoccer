"""Zoom into the kick window of the motion: print per-frame foot/torso state around
the fast swing, determine the robot's forward direction from torso velocity, and
report the ball placement relative to (a) torso frame0 and (b) torso at contact.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("motion", type=Path)
ap.add_argument("--ball-radius", type=float, default=0.11)
ap.add_argument("--kick-body", type=int, default=19)
ap.add_argument("--anchor-body", type=int, default=13)
ap.add_argument("--lo", type=int, default=230)
ap.add_argument("--hi", type=int, default=290)
args = ap.parse_args()

data = np.load(args.motion, allow_pickle=True)
fps = float(np.asarray(data["fps"]).item())
bp = np.asarray(data["body_pos_w"]); bv = np.asarray(data["body_lin_vel_w"])
bq = np.asarray(data["body_quat_w"])
T = bp.shape[0]
t = np.arange(T) / fps
r = args.ball_radius

kf = args.kick_body
af = args.anchor_body
fp = bp[:, kf, :]; fv = bv[:, kf, :]
ap_pos = bp[:, af, :]; av = bv[:, af, :]

# forward direction from torso mean velocity over the kick window
vwin = av[args.lo:args.hi, :2].mean(axis=0)
fwd = vwin / (np.linalg.norm(vwin) + 1e-9)
print(f"torso mean vel over window: ({vwin[0]:.4f},{vwin[1]:.4f})  forward_dir=({fwd[0]:.4f},{fwd[1]:.4f})")
print(f"torso frame0 xy = ({ap_pos[0,0]:.4f},{ap_pos[0,1]:.4f})")

print(f"\n{'f':>4}{'t':>7}{'foot_z':>9}{'foot_x':>9}{'foot_y':>9}{'vx':>8}{'vy':>8}{'sxy':>8}{'torso_x':>9}{'torso_y':>9}{'fwd(f)':>8}{'side(f)':>9}")
for f in range(args.lo, args.hi):
    rel = fp[f, :2] - ap_pos[0, :2]
    fwd_comp = rel @ fwd
    side_comp = rel @ np.array([-fwd[1], fwd[0]])
    print(f"{f:>4}{t[f]:>7.3f}{fp[f,2]:>9.4f}{fp[f,0]:>9.4f}{fp[f,1]:>9.4f}"
          f"{fv[f,0]:>8.3f}{fv[f,1]:>8.3f}{np.linalg.norm(fv[f,:2]):>8.3f}"
          f"{ap_pos[f,0]:>9.4f}{ap_pos[f,1]:>9.4f}{fwd_comp:>8.4f}{side_comp:>9.4f}")

# Candidate contact frames: foot_z in [r, 2r] AND moving forward (fwd component of vel > 0)
# pick the frame with max forward velocity while foot is at ball height
reach_z = 2 * r
cand = []
for f in range(T):
    if r - 0.05 <= fp[f, 2] <= reach_z + 0.02:
        vf = fv[f, :2] @ fwd
        if vf > 0.5:
            cand.append((f, fp[f,2], np.linalg.norm(fv[f,:2]), vf, fp[f,:2]-ap_pos[0,:2], ap_pos[f,:2]-ap_pos[0,:2]))
print(f"\nCandidate contact frames (z in [{r-0.05:.3f},{reach_z+0.02:.3f}], fwd vel>0.5): {len(cand)}")
print(f"{'f':>4}{'t':>7}{'z':>8}{'sxy':>8}{'vfwd':>8}{'foot_local':>22}{'torso_local':>22}")
for f, z, sxy, vf, fl, tl in cand:
    print(f"{f:>4}{t[f]:>7.3f}{z:>8.4f}{sxy:>8.3f}{vf:>8.3f}  ({fl[0]:+.4f},{fl[1]:+.4f})  ({tl[0]:+.4f},{tl[1]:+.4f})")

# Best strike point: max forward velocity among ball-height frames
if cand:
    best = max(cand, key=lambda c: c[3])
    f, z, sxy, vf, fl, tl = best
    print(f"\n>>> BEST strike frame (max fwd vel at ball height): frame {f}, t={t[f]:.3f}s")
    print(f"    foot_local (ball rel torso-start) = ({fl[0]:+.4f}, {fl[1]:+.4f})")
    print(f"    forward comp = {fl@fwd:+.4f} m,  side comp = {fl@np.array([-fwd[1],fwd[0]]):+.4f} m")
    print(f"    torso_local at that frame        = ({tl[0]:+.4f}, {tl[1]:+.4f})")
    print(f"    ball rel torso-at-contact        = ({(fp[f,:2]-ap_pos[f,:2])[0]:+.4f}, {(fp[f,:2]-ap_pos[f,:2])[1]:+.4f})")

"""Compute candidate fixed ball positions for style001 from the kick swing.
Reports foot xy (motion-world and relative to torso-start) at several strike
definitions, plus the foot's forward extent so we can offset for ball radius.
"""
import numpy as np
from pathlib import Path

data = np.load("motions/soccer-stylized/football_stylized-001_right.npz", allow_pickle=True)
fps = float(np.asarray(data["fps"]).item())
bp = np.asarray(data["body_pos_w"]); bv = np.asarray(data["body_lin_vel_w"])
T = bp.shape[0]; t = np.arange(T)/fps
r = 0.11

# bodies by behavior (from prior analysis): kick=19(right ankle), stance=14, anchor=13(torso)
KF, AF = 19, 13
fp = bp[:, KF, :]; fv = bv[:, KF, :]
ap0 = bp[0, AF, :2]

# torso forward dir from mean velocity over the fast-swing window 250..265
fwd = bv[250:265, AF, :2].mean(axis=0)
fwd /= np.linalg.norm(fwd)
print(f"forward_dir (world) = ({fwd[0]:.4f},{fwd[1]:.4f})   torso_start xy = ({ap0[0]:.4f},{ap0[1]:.4f})")

sxy = np.linalg.norm(fv[:, :2], axis=-1)
maxs = sxy.max()
fast = sxy > 0.5*maxs          # fast-swing frames
desc = np.r_[False, fp[1:,2] < fp[:-1,2]]   # descending
print(f"max foot speed = {maxs:.3f} @f{sxy.argmax()}  fast frames: {np.nonzero(fast)[0].tolist()}")

# Candidate strike frames
cands = {}
cands["A max-speed (current)"] = int(sxy.argmax())                                   # f258
cands["B lowest-z during fast swing"] = int(np.argmin(np.where(fast, fp[:,2], np.inf)))  # f260
# ball-center-height crossing (sole offset ~0.064 from stance foot min_z): link_z ~ 0.174
target_link_z = 0.11 + 0.064
cross = np.argmin(np.abs(fp[:,2] - target_link_z))
cands["C link-z closest to 0.174 (sole=ball-center)"] = int(cross)
# forward-most point of the fast swing (max forward displacement)
fwdpos = (fp[:, :2] - ap0) @ fwd
cands["D max forward reach during fast swing"] = int(np.argmax(np.where(fast, fwdpos, -np.inf)))

print(f"\n{'method':<46}{'f':>4}{'t':>7}{'link_z':>8}{'sxy':>8}{'foot_world':>24}{'foot_local':>22}")
for k, f in cands.items():
    fw = fp[f, :2]; fl = fw - ap0
    print(f"{k:<46}{f:>4}{t[f]:>7.3f}{fp[f,2]:>8.4f}{sxy[f]:>8.3f}  ({fw[0]:+.4f},{fw[1]:+.4f})  ({fl[0]:+.4f},{fl[1]:+.4f})")

# Foot forward extent from URDF collision cylinders (x up to ~0.085 from link origin)
foot_fwd_extent = 0.085
print(f"\nfoot forward extent (link origin -> toe) ~ {foot_fwd_extent} m")
print(f"ball radius = {r} m")
print("=> to strike the ball with the toe, ball center should sit ~ (toe_extent + ball_radius)")
print("   = {:.3f} m further forward than the link origin at the contact frame.\n".format(foot_fwd_extent+r))

for k, f in cands.items():
    fl = fp[f, :2] - ap0
    ball_local = fl + (foot_fwd_extent + r)*fwd
    print(f"  {k:<46} ball_local(toe-corrected) = ({ball_local[0]:+.4f}, {ball_local[1]:+.4f})")

"""Verify the ball position with ball_forward_offset applied along foot swing dir."""
import numpy as np
import torch

data = np.load("motions/soccer-stylized/football_stylized-001_right.npz", allow_pickle=True)
bp = np.asarray(data["body_pos_w"]); bv = np.asarray(data["body_lin_vel_w"])
T, B, _ = bp.shape
sxy = np.linalg.norm(bv[..., :2], axis=-1)
feet = [i for i in range(B) if bp[:, i, 2].min() < 0.15]
kick = max(feet, key=lambda i: sxy[:, i].max())
anchor = max(range(B), key=lambda i: bp[:, i, 2].mean())
anchor0 = bp[0, anchor, :2]

fp = torch.from_numpy(bp[:, kick, :]); fv = torch.from_numpy(bv[:, kick, :])
foot_z = fp[:, 2]; foot_sxy = torch.norm(fv[:, :2], dim=-1)
fast_mask = foot_sxy > 0.5*foot_sxy.max()
z_in_fast = torch.where(fast_mask, foot_z, torch.full_like(foot_z, float("inf")))
best = int(z_in_fast.argmin())
strike = fp[best, :2].clone()
vxy = fv[best, :2]; vn = torch.norm(vxy)
print(f"strike frame={best} foot_z={foot_z[best]:.4f} sxy={foot_sxy[best]:.3f}")
print(f"swing dir (world) = ({vxy[0]/vn:+.4f}, {vxy[1]/vn:+.4f})")
for off in [0.0, 0.15]:
    pos = strike + off*(vxy/vn)
    loc = pos.numpy() - anchor0
    print(f"  offset={off:.2f}: ball_world=({pos[0]:+.4f},{pos[1]:+.4f})  ball_local=({loc[0]:+.4f},{loc[1]:+.4f})")

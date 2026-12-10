"""Run the ACTUAL MotionCommand._compute_kick_contact_positions to get the real strike point."""
import os, sys, math
import numpy as np
import torch

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True)
simulation_app = app.app

# Patch: build the MotionCommand without a full env by calling the loader + heuristic directly.
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, Articulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.configclass import configclass
from soccer.robots.g1 import G1_CYLINDER_CFG

@configclass
class S(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/g", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

sim_cfg = sim_utils.SimulationCfg(device="cpu"); sim_cfg.dt = 0.02
sim = SimulationContext(sim_cfg); sim.reset()
scene = InteractiveScene(S(num_envs=1, env_spacing=2.0)); sim.reset(); scene.update(0.02)
robot = scene["robot"]

cfg_body_names = ["pelvis","left_hip_roll_link","left_knee_link","left_ankle_roll_link",
    "right_hip_roll_link","right_knee_link","right_ankle_roll_link","torso_link",
    "left_shoulder_roll_link","left_elbow_link","left_wrist_yaw_link",
    "right_shoulder_roll_link","right_elbow_link","right_wrist_yaw_link"]
body_indexes = torch.tensor(robot.find_bodies(cfg_body_names, preserve_order=True)[0], dtype=torch.long)

print("=== ACTUAL body_indexes mapping ===", flush=True)
for n, i in zip(cfg_body_names, body_indexes.tolist()):
    print(f"  {n:30s} -> native {i}", flush=True)

# Now load the motion and run the real heuristic
from soccer.tasks.tracking.mdp.commands_multi_motion_soccer import MultiMotionLoader
motion_files = ["motions/soccer-stylized/football_stylized-001_right.npz"]
motion = MultiMotionLoader(motion_files, body_indexes, device="cpu")

# Replicate _compute_kick_contact_positions for motion 0
m_idx = 0
motion_len = int(motion.file_lengths[m_idx].item())
label = "right"
foot_name = f"{label}_ankle_roll_link"
foot_idx = cfg_body_names.index(foot_name)
print(f"\nfoot_name={foot_name} cfg_idx={foot_idx} native_idx={body_indexes[foot_idx].item()}", flush=True)

foot_pos = motion.body_pos_w[m_idx, :motion_len, foot_idx]   # re-indexed property
foot_vel = motion.body_lin_vel_w[m_idx, :motion_len, foot_idx]
foot_z = foot_pos[:, 2]
foot_speed_xy = torch.norm(foot_vel[:, :2], dim=-1)
fast_thresh = 0.5 * float(foot_speed_xy.max())
fast_mask = foot_speed_xy > fast_thresh
z_in_fast = torch.where(fast_mask, foot_z, torch.full_like(foot_z, float("inf")))
best = int(z_in_fast.argmin())
strike_xy = foot_pos[best, :2].clone()
fwd = 0.15
vxy = foot_vel[best, :2]; vn = torch.norm(vxy)
if vn > 1e-6: strike_xy = strike_xy + fwd * (vxy / vn)

print(f"\n=== ACTUAL strike frame = {best} (t={best*0.02:.2f}s) ===", flush=True)
print(f"  foot_z={foot_z[best]:.3f}  speed={foot_speed_xy[best]:.2f}  fast_thresh={fast_thresh:.2f}", flush=True)
print(f"  strike_xy (with fwd offset) = ({strike_xy[0]:+.3f}, {strike_xy[1]:+.3f})", flush=True)

# Also check first-frame anchor (the buggy one)
anchor_body_idx = cfg_body_names.index("torso_link")
print(f"\n  motion_anchor_body_index (cfg idx) = {anchor_body_idx}", flush=True)
print(f"  native body for torso_link = {body_indexes[anchor_body_idx].item()}", flush=True)
# get_first_frame_anchor_pos uses RAW _body_pos_w with cfg index (the bug)
raw_anchor = motion._body_pos_w[m_idx, 0, anchor_body_idx]
print(f"  RAW first_anchor (body_pos_w[0,{anchor_body_idx}]) = ({raw_anchor[0]:+.3f}, {raw_anchor[1]:+.3f}, {raw_anchor[2]:.3f})", flush=True)
# What it SHOULD be (re-indexed torso):
correct_anchor = motion.body_pos_w[m_idx, 0, anchor_body_idx]
print(f"  REINDEXED first_anchor (torso) = ({correct_anchor[0]:+.3f}, {correct_anchor[1]:+.3f}, {correct_anchor[2]:.3f})", flush=True)

# Show foot speed at both swings
for f in [106, 119, 258, 260]:
    if f < motion_len:
        print(f"  foot@f{f}(t={f*0.02:.2f}s): pos=({foot_pos[f,0]:+.3f},{foot_pos[f,1]:+.3f},{foot_z[f]:.3f}) speed={foot_speed_xy[f]:.2f}", flush=True)

simulation_app.close()

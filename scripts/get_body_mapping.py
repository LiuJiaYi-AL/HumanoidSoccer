"""Get the native body order and cfg.body_names -> native index mapping by spawning the G1 robot."""
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True)
simulation_app = app.app

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, Articulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.configclass import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from soccer.robots.g1 import G1_CYLINDER_CFG


@configclass
class ReplaySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


sim_cfg = sim_utils.SimulationCfg(device="cpu")
sim_cfg.dt = 0.02
sim = SimulationContext(sim_cfg)
scene = InteractiveScene(ReplaySceneCfg(num_envs=1, env_spacing=2.0))
sim.reset()
scene.update(0.02)

robot = scene["robot"]
body_names = robot.body_names
print(f"\n=== Native body order ({len(body_names)} bodies) ===", flush=True)
for i, name in enumerate(body_names):
    print(f"  {i:2d}: {name}", flush=True)

cfg_body_names = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]
indices, names = robot.find_bodies(cfg_body_names, preserve_order=True)
print(f"\n=== cfg.body_names -> native index mapping ===", flush=True)
for cfg_name, native_idx in zip(cfg_body_names, indices):
    print(f"  {cfg_name:30s} -> native {native_idx.item()}", flush=True)

print(f"\n=== right_ankle_roll_link native = {indices[6].item()}, torso_link native = {indices[7].item()} ===", flush=True)

simulation_app.close()

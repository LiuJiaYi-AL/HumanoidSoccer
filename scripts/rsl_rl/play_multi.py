"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to a single motion file. When specified, only this motion is played and exported.")
parser.add_argument("--motion_path", type=str, default=None, help="The path to the directory containing motion files for random sampling (no export).")

parser.add_argument("--export_motion_name", type=str, default=None, help="Select one motion for exporter (required when --motion_file is used).")

# Destination (post-kick target) sampling overrides for visualization / eval.
parser.add_argument(
    "--destination_sample_mode",
    type=str,
    default=None,
    choices=("rectangle", "goalkeeper_regions"),
    help="Override target-destination sampling: goalkeeper_regions (6 catch windows) or rectangle (legacy).",
)
parser.add_argument(
    "--destination_region_set",
    type=str,
    default=None,
    choices=("train", "eval"),
    help="Which goalkeeper range set to use: train (replay windows) or eval (evalw/evalh).",
)
parser.add_argument("--destination_depth", type=float, default=None, help="Keeper-plane / goal-line depth along y (default -5.0).")
parser.add_argument(
    "--destination_depth_jitter",
    type=float,
    default=None,
    help="Half-range of uniform jitter applied to the goal-line depth y (default 0.0).",
)
parser.add_argument(
    "--destination_center_jitter",
    type=float,
    default=None,
    help="Fraction of half a window used as jitter on the commanded catch-window center (default 0 = exact center).",
)
parser.add_argument(
    "--destination_flip_lateral",
    action="store_true",
    default=False,
    help="Mirror the lateral (x) axis when sampling goalkeeper regions.",
)
parser.add_argument(
    "--destination_style_ids",
    type=str,
    default=None,
    help="Comma-separated style/region ids to sample aims from (e.g. '0,1' for hand-only). Default: the env cfg's destination_style_ids.",
)

# Ball-trajectory recording for keeper replay/training.
parser.add_argument(
    "--record_trajectories",
    action="store_true",
    default=False,
    help="Record per-frame ball trajectories from the Isaac Lab play env to npz files for keeper training.",
)
parser.add_argument(
    "--record_trajectory_dir",
    type=str,
    default=None,
    help="Directory for trajectory npz files (default: <ckpt-dir>/trajectories).",
)
parser.add_argument(
    "--record_max_episodes",
    type=int,
    default=500,
    help="Stop the play loop after this many trajectory files have been written.",
)
parser.add_argument(
    "--record_region_choices",
    type=str,
    default="0,1",
    help="Comma-separated region ids to KEEP (others are discarded). Default '0,1' = hand only.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import glob
import pathlib
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import soccer.tasks  # noqa: F401
from soccer.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

def get_motion_files(motion_path: str) -> list[str]:
    """
    Get a list of motion files.
    
    Args:
        motion_path: File path or directory path.
        
    Returns:
        List of motion file paths.
    """
    if os.path.isfile(motion_path):
        # Single-file input.
        return [motion_path]
    elif os.path.isdir(motion_path):
        # Directory input: collect all .npz files.
        motion_files = glob.glob(os.path.join(motion_path, "*.npz"))
        if not motion_files:
            raise ValueError(f"No .npz files found in directory: {motion_path}")
        motion_files.sort()
        print(f"Found {len(motion_files)} motion files in {motion_path}")
        for file in motion_files:
            print(f"  - {os.path.basename(file)}")
        return motion_files
    else:
        raise ValueError(f"Invalid path: {motion_path}. Must be a file or directory.")

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    if env_cfg.scene.num_envs and env_cfg.scene.num_envs > 1:
        env_cfg.viewer.origin_type = None
        env_cfg.viewer.asset_name = None

    # Keep training configs' debug_vis on; disable markers only for playback.
    # Retain green/red target-ball markers used by soccer tasks.
    if hasattr(env_cfg.scene, "contact_forces"):
        env_cfg.scene.contact_forces.debug_vis = False
    if hasattr(env_cfg.scene, "soccer_ball_contact"):
        env_cfg.scene.soccer_ball_contact.debug_vis = False
    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
        env_cfg.commands.motion.debug_vis = False

    # Apply destination-sampling overrides from the CLI (same as train_multi.py).
    motion_cfg = env_cfg.commands.motion
    if args_cli.destination_sample_mode is not None:
        motion_cfg.destination_sample_mode = args_cli.destination_sample_mode
    if args_cli.destination_region_set is not None:
        motion_cfg.destination_region_set = args_cli.destination_region_set
    if args_cli.destination_depth is not None:
        motion_cfg.destination_depth = args_cli.destination_depth
    if args_cli.destination_depth_jitter is not None:
        motion_cfg.destination_depth_jitter = args_cli.destination_depth_jitter
    if args_cli.destination_center_jitter is not None:
        motion_cfg.destination_center_jitter = args_cli.destination_center_jitter
    if args_cli.destination_flip_lateral:
        motion_cfg.destination_flip_lateral = True
    if args_cli.destination_style_ids is not None:
        ids = tuple(int(s) for s in args_cli.destination_style_ids.split(",") if s.strip() != "")
        if not ids:
            raise ValueError("--destination_style_ids must list at least one id (0..5)")
        motion_cfg.destination_style_ids = ids
    print(
        "[INFO] Destination sampling: "
        f"mode={motion_cfg.destination_sample_mode} "
        f"region_set={motion_cfg.destination_region_set} "
        f"depth={motion_cfg.destination_depth} "
        f"depth_jitter={motion_cfg.destination_depth_jitter} "
        f"center_jitter={getattr(motion_cfg, 'destination_center_jitter', 0.0)} "
        f"flip_lateral={motion_cfg.destination_flip_lateral} "
        f"style_ids={tuple(motion_cfg.destination_style_ids)}"
    )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    motion_files: list[str] = []

    if args_cli.wandb_path:
        import wandb

        run_path = args_cli.wandb_path

        api = wandb.Api()
        if "model" in args_cli.wandb_path:
            run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        wandb_run = api.run(run_path)
        # loop over files in the run
        files = [file.name for file in wandb_run.files() if "model" in file.name]
        # files are all model_xxx.pt find the largest filename
        if "model" in args_cli.wandb_path:
            file = args_cli.wandb_path.split("/")[-1]
        else:
            file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))

        wandb_file = wandb_run.file(str(file))
        wandb_file.download("./logs/rsl_rl/temp", replace=True)

        print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        resume_path = f"./logs/rsl_rl/temp/{file}"

        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file
            motion_files = [args_cli.motion_file]

        art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
        if art is None:
            print("[WARN] No model artifact found in the run.")
        else:
            env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")

    else:
        # Select single-motion or multi-motion mode from CLI args.
        if args_cli.motion_file is not None:
            # Single-motion mode: play and export.
            motion_files = [args_cli.motion_file]
            print(f"[INFO]: Using single motion file: {args_cli.motion_file}")
        elif args_cli.motion_path is not None:
            # Multi-motion mode: random sampling for playback (no export by default).
            motion_files = get_motion_files(args_cli.motion_path)
        else:
            raise ValueError("Either --motion_file or --motion_path must be specified.")
        
        env_cfg.commands.motion.motion_files = motion_files
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_targets: list[tuple[str, str]] = []

    if args_cli.motion_file is not None:
        # Single-file mode: export directly using the requested name or file name.
        export_name = args_cli.export_motion_name or os.path.basename(args_cli.motion_file)
        export_targets.append((args_cli.motion_file, export_name))
    elif args_cli.motion_path is not None and args_cli.export_motion_name is not None:
        # Directory mode: export by matching names from export_motion_name.
        if args_cli.export_motion_name.strip().lower() == "all":
            export_targets = [(mf, os.path.basename(mf)) for mf in motion_files]
        else:
            requested_names = [n.strip() for n in args_cli.export_motion_name.split(",") if n.strip()]
            for name in requested_names:
                match = next(
                    (
                        mf
                        for mf in motion_files
                        if os.path.splitext(os.path.basename(mf))[0] == os.path.splitext(name)[0]
                        or os.path.basename(mf) == name
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(f"Requested export motion '{name}' not found in {args_cli.motion_path}.")
                export_targets.append((match, name))

    if export_targets:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        ckpt = args_cli.checkpoint.split('_')[1].split('.')[0]

        for motion_file, export_name in export_targets:
            export_stem = os.path.splitext(export_name)[0]
            filename = f"policy_{ckpt}_{export_stem}.onnx"
            export_motion_policy_as_onnx(
                env.unwrapped,
                ppo_runner.alg.policy,
                normalizer=ppo_runner.obs_normalizer,
                path=export_model_dir,
                filename=filename,
                motion_name=export_name,
            )
            attach_onnx_metadata(
                env.unwrapped,
                args_cli.wandb_path if args_cli.wandb_path else "none",
                export_model_dir,
                filename=filename,
            )
            print(f"[INFO]: Exported policy for {export_name} to: {os.path.join(export_model_dir, filename)}")
    else:
        print("[INFO]: Skipping policy export (set --export_motion_name to enable export).")
    
    # reset environment
    # breakpoint()
    obs, _ = env.get_observations()
    timestep = 0

    # --- Ball-trajectory recording setup (Isaac Lab env) ---
    do_record = bool(args_cli.record_trajectories)
    if do_record:
        import numpy as np
        unwrapped = env.unwrapped
        ball_entity = unwrapped.scene["soccer_ball"]
        cmd_term = unwrapped.command_manager.get_term("motion")
        env_origins = unwrapped.scene.env_origins
        num_envs_rec = int(unwrapped.num_envs)
        # Control-step dt (seconds per env.step()).
        try:
            control_dt = float(unwrapped.step_dt)
        except AttributeError:
            control_dt = float(env_cfg.decimation) * float(env_cfg.sim.dt)
        record_dir = pathlib.Path(args_cli.record_trajectory_dir) if args_cli.record_trajectory_dir else pathlib.Path(log_dir) / "trajectories"
        record_dir.mkdir(parents=True, exist_ok=True)
        region_filter = {int(s) for s in args_cli.record_region_choices.split(",") if s.strip() != ""}
        max_save = int(args_cli.record_max_episodes)
        print(
            "[INFO] Trajectory recording: "
            f"dir={record_dir} max_episodes={max_save} keep_regions={sorted(region_filter)} control_dt={control_dt:.4f}s"
        )
        # Per-env buffers (local frame: world - env_origins).
        buf_pos: list[list[np.ndarray]] = [[] for _ in range(num_envs_rec)]
        buf_vel: list[list[np.ndarray]] = [[] for _ in range(num_envs_rec)]
        buf_meta: list[dict | None] = [None] * num_envs_rec
        prev_ball_world = ball_entity.data.root_pos_w.clone()
        saved_count = 0
        # crossing detection state (per env).
        prev_ball_local_y = (ball_entity.data.root_pos_w - env_origins)[:, 1].clone()
        crossing_seen = torch.zeros(num_envs_rec, dtype=torch.bool, device=unwrapped.device)

        def _finalize(env_id: int, out_dir: pathlib.Path, idx: int) -> int:
            meta = buf_meta[env_id]
            frames = buf_pos[env_id]
            if meta is None or len(frames) < 2:
                buf_pos[env_id] = []
                buf_vel[env_id] = []
                buf_meta[env_id] = None
                return idx
            if meta["region"] not in region_filter:
                buf_pos[env_id] = []
                buf_vel[env_id] = []
                buf_meta[env_id] = None
                return idx
            path = out_dir / f"serve_{idx:05d}.npz"
            np.savez(
                path,
                ball_pos_local=np.stack(frames, axis=0),
                ball_vel_local=np.stack(buf_vel[env_id], axis=0),
                dt=np.array(control_dt, dtype=np.float64),
                goal_local=meta["goal"],
                goal_region=np.array(meta["region"], dtype=np.int64),
                spawn_ball_local=meta["spawn"],
                crossing_xyz_local=meta["crossing_xyz"],
                crossing_time=np.array(meta["crossing_time"], dtype=np.float64),
                env_id=np.array(env_id, dtype=np.int64),
            )
            buf_pos[env_id] = []
            buf_vel[env_id] = []
            buf_meta[env_id] = None
            return idx + 1

    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)

        if do_record:
            ball_world = ball_entity.data.root_pos_w
            ball_vel_world = ball_entity.data.root_lin_vel_w
            ball_local = ball_world - env_origins
            cur_local_y = ball_local[:, 1]
            dest_y = cmd_term.target_destination_pos[:, 1]
            # Reset detection: ball teleports between consecutive control steps.
            moved = (ball_world - prev_ball_world).norm(dim=-1)
            reset_mask = moved > 0.5
            # Crossing detection (sign change of (ball_y - dest_y)) for the current step.
            prev_sign = (prev_ball_local_y - dest_y) > 0.0
            curr_sign = (cur_local_y - dest_y) > 0.0
            crossed = (~crossing_seen) & (~prev_sign) & curr_sign & ((cur_local_y - prev_ball_local_y).abs() > 1e-8)
            # Per-env finalize / append (only iterate envs that reset or crossed for crossing meta).
            reset_idx = torch.nonzero(reset_mask, as_tuple=False).flatten().tolist()
            for i in reset_idx:
                saved_count = _finalize(i, record_dir, saved_count)
                crossing_seen[i] = False
            crossed_idx = torch.nonzero(crossed, as_tuple=False).flatten().tolist()
            # Snapshot current state once for append.
            ball_local_np = ball_local.detach().cpu().numpy()
            ball_vel_local_np = ball_vel_world.detach().cpu().numpy()
            region_ids = cmd_term.destination_region_id.detach().cpu().tolist()
            goal_local = cmd_term.target_destination_pos.detach().cpu().numpy()
            spawn_local = cmd_term.soccer_ball_pos.detach().cpu().numpy()
            for i in crossed_idx:
                if buf_meta[i] is None:
                    continue
                # Interpolate crossing point at the keeper plane (local frame).
                py = float(prev_ball_local_y[i].item())
                cy = float(cur_local_y[i].item())
                dy = cy - py
                denom = dy if abs(dy) > 1e-8 else 1e-8
                alpha = (float(dest_y[i].item()) - py) / denom
                alpha = max(0.0, min(1.0, alpha))
                # Use prev/cur ball local positions captured this step.
                pprev = prev_ball_world[i].detach().cpu().numpy() - env_origins[i].detach().cpu().numpy()
                pcurr = ball_local_np[i]
                cx = pprev[0] + alpha * (pcurr[0] - pprev[0])
                cz = pprev[2] + alpha * (pcurr[2] - pprev[2])
                buf_meta[i]["crossing_xyz"] = np.array([cx, float(dest_y[i].item()), cz], dtype=np.float64)
                buf_meta[i]["crossing_time"] = float(len(buf_pos[i])) * control_dt
                crossing_seen[i] = True
            # Append current frame to every env buffer.
            for i in range(num_envs_rec):
                buf_pos[i].append(ball_local_np[i].copy())
                buf_vel[i].append(ball_vel_local_np[i].copy())
                if buf_meta[i] is None:
                    buf_meta[i] = {
                        "region": int(region_ids[i]),
                        "goal": goal_local[i].copy(),
                        "spawn": spawn_local[i].copy(),
                        "crossing_xyz": np.full(3, np.nan, dtype=np.float64),
                        "crossing_time": float("nan"),
                    }
                    crossing_seen[i] = False
            prev_ball_world = ball_world.clone()
            prev_ball_local_y = cur_local_y.clone()
            if saved_count >= max_save:
                print(f"[INFO] Reached record_max_episodes={max_save}. Stopping play loop.")
                break

        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

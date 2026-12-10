#!/usr/bin/env python3
"""CLI entry point for the MuJoCo soccer experiment."""

# Force EGL for MuJoCo offscreen rendering before mujoco is imported. EGL works
# on Blackwell GPUs where Isaac Sim's RTX/iray renderer crashes, and also works
# headless. Override by setting MUJOCO_GL in the shell before launching.
import os

os.environ.setdefault("MUJOCO_GL", "egl")

try:
    from mujoco_soccer.cli import main
except ModuleNotFoundError as exc:
    if exc.name != "mujoco_soccer":
        raise
    from exp.mujoco_soccer.cli import main


if __name__ == "__main__":
    main()

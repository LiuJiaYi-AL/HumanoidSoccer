"""Package containing task implementations for various robotic environments."""

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##


# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils"]
# Import all configs in this package.
# NOTE: wrapped in try/except so that a single broken sub-config (e.g. one
# using an IsaacLab API renamed/removed in a newer IsaacLab) does not abort
# `import soccer`. Downstream code that needs a specific submodule should
# import it directly (e.g. `from soccer.tasks.tracking.mdp import ...`).
try:
    import_packages(__name__, _BLACKLIST_PKGS)
except Exception as e:  # pragma: no cover - depends on IsaacLab version
    print(f"[soccer] Skipped eager task-config import due to: {type(e).__name__}: {e}")

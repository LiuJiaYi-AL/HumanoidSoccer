"""Keeper catch-window targets the kicker should feed.

The keeper replay pipeline classifies a recorded ball by the (y, z) where it
crosses the keeper's x-plane (about x = 0~0.1 m). Balls that miss every style
window are dropped. The six windows, aim centers, and catch sides match
``AMP_STYLE_KEYS`` / ``command_ranges`` in Humanoid-Goalkeeper:

    id  style      window y (m)    window z (m)    aim (y, z)     catch with
    0   lefthand   [ 0.2,  1.2]    [0.4, 1.2]     ( 0.70, 0.80)  left hand
    1   righthand  [-1.2, -0.2]    [0.4, 1.2]     (-0.70, 0.80)  right hand
    2   leftjump   [ 0.0,  1.0]    [1.2, 1.6]     ( 0.50, 1.40)  left hand
    3   rightjump  [-1.0,  0.0]    [1.2, 1.6]     (-0.50, 1.40)  right hand
    4   leftstep   [ 0.2,  1.2]    [0.1, 0.3]     ( 0.70, 0.20)  left foot
    5   rightstep  [-1.2, -0.2]    [0.1, 0.3]     (-0.70, 0.20)  right foot

The kicker aims at those six distinct centers (never collapsed to one point).
Replay still accepts a landing about half a window off the center
(lateral ±0.4~0.5 m, height ±0.1~0.4 m); that is execution tolerance, not
command jitter. Optional ``jitter_scale`` can spread the commanded point,
but the default is the exact center. Samples are clamped out of the
forbidden gaps the replay pipeline also rejects.

All ranges are in the *kicker* robot-local frame (kicker at origin, facing +x,
goal at +x). The goalkeeper's keeper-local frame has the goal at -x, so the y
axis is preserved as-is; flip ``--goal-region-flip-y`` if your left/right
convention differs. The aim-point x = 0.1 m is the keeper plane; here that
becomes ``goal_x`` (``--goal`` X).
"""

from __future__ import annotations

import numpy as np

# Must match Humanoid-Goalkeeper AMP_STYLE_KEYS / command_ranges ids 0..5.
STYLE_NAMES: dict[int, str] = {
    0: "lefthand",
    1: "righthand",
    2: "leftjump",
    3: "rightjump",
    4: "leftstep",
    5: "rightstep",
}
# Back-compat alias used by plot_goal_regions.py.
REGION_NAMES = STYLE_NAMES

# Keeper-local (y, z) aim centers. x of each center is the keeper plane (~0.1 m).
AIM_CENTERS_YZ: dict[int, tuple[float, float]] = {
    0: (0.70, 0.80),
    1: (-0.70, 0.80),
    2: (0.50, 1.40),
    3: (-0.50, 1.40),
    4: (0.70, 0.20),
    5: (-0.70, 0.20),
}

KEEPER_CATCH_SIDE: dict[int, str] = {
    0: "left_hand",
    1: "right_hand",
    2: "left_hand",
    3: "right_hand",
    4: "left_foot",
    5: "right_foot",
}

# (y_min, y_max, z_min, z_max) per region, indexed by region id 0..5.
GOALKEEPER_GOAL_REGIONS: dict[str, dict[int, tuple[float, float, float, float]]] = {
    "train": {
        0: (0.2, 1.2, 0.4, 1.2),
        1: (-1.2, -0.2, 0.4, 1.2),
        2: (0.0, 1.0, 1.2, 1.6),
        3: (-1.0, 0.0, 1.2, 1.6),
        4: (0.2, 1.2, 0.1, 0.3),
        5: (-1.2, -0.2, 0.1, 0.3),
    },
    "eval": {
        0: (0.0, 1.5, 0.3, 1.5),
        1: (-1.5, 0.0, 0.3, 1.5),
        2: (0.0, 1.5, 1.2, 1.8),
        3: (-1.5, 0.0, 1.2, 1.8),
        4: (0.0, 1.5, 0.1, 0.3),
        5: (-1.5, 0.0, 0.1, 0.3),
    },
}

CHEST_Y_GAP = 0.2
CHEST_Z = (0.3, 1.2)
Y_LIMIT = 1.5
Z_LIMIT = (0.1, 1.8)


def clamp_feed_yz(
    y: float,
    z: float,
    side_sign: float | None = None,
) -> tuple[float, float]:
    """Push (y, z) out of the forbidden gaps the replay pipeline drops."""
    y = float(np.clip(y, -Y_LIMIT, Y_LIMIT))
    z = float(np.clip(z, Z_LIMIT[0], Z_LIMIT[1]))
    if CHEST_Z[0] <= z <= CHEST_Z[1] and abs(y) < CHEST_Y_GAP:
        if side_sign is None:
            side_sign = 1.0 if y >= 0.0 else -1.0
        y = float(np.sign(side_sign) or 1.0) * CHEST_Y_GAP
    return y, z


def sample_goal_local_xyz(
    goal_x: float,
    region_set: str,
    rng: np.random.Generator,
    flip_y: bool = False,
    region: int | None = None,
    jitter_scale: float = 0.0,
    region_choices: tuple[int, ...] | list[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Sample a 3D goal point at one of the six keeper catch-window centers.

    Args:
        goal_x: Forward distance from kicker to the keeper plane / goal line (m).
        region_set: ``"train"`` or ``"eval"`` (width/height vs evalw/evalh).
        rng: Numpy generator used to pick the region and the y/z jitter.
        flip_y: Negate the sampled y to mirror left/right.
        region: Force a specific region id (0..5). If ``None``, sample uniformly
            (or from ``region_choices`` when provided).
        jitter_scale: Fraction of half a window used as triangular jitter on
            the commanded point. Default 0 aims at the exact center. 1.0 ≈
            lateral ±0.4~0.5 m, height ±0.1~0.4 m.
        region_choices: Optional subset of region ids to sample from (e.g.
            ``(0, 1)`` for hand-only serves). Ignored when ``region`` is given.

    Returns:
        ``(goal_local_xyz, region_id)`` where ``goal_local_xyz`` is a length-3
        ``[x, y, z]`` array in meters.
    """
    if region_set not in GOALKEEPER_GOAL_REGIONS:
        raise ValueError(f"unknown region_set {region_set!r}; expected 'train' or 'eval'")
    regions = GOALKEEPER_GOAL_REGIONS[region_set]
    if region is not None:
        region_id = int(region)
    elif region_choices is not None:
        choices = [int(c) for c in region_choices]
        if not choices:
            raise ValueError("region_choices must be a non-empty subset of 0..5")
        bad = [c for c in choices if c not in regions]
        if bad:
            raise ValueError(f"region_choices {bad} not in region_set {region_set!r}; expected 0..5")
        region_id = int(rng.choice(choices))
    else:
        region_id = int(rng.integers(0, len(regions)))
    if region_id not in regions:
        raise ValueError(f"invalid region id {region_id}; expected 0..5")
    y_min, y_max, z_min, z_max = regions[region_id]
    cy, cz = AIM_CENTERS_YZ[region_id]
    scale = max(0.0, float(jitter_scale))
    half_y = 0.5 * (y_max - y_min) * scale
    half_z = 0.5 * (z_max - z_min) * scale
    if half_y > 0.0:
        y = float(rng.triangular(cy - half_y, cy, cy + half_y))
    else:
        y = float(cy)
    if half_z > 0.0:
        z = float(rng.triangular(cz - half_z, cz, cz + half_z))
    else:
        z = float(cz)
    y = float(np.clip(y, y_min, y_max))
    z = float(np.clip(z, z_min, z_max))
    side_sign = 1.0 if cy >= 0.0 else -1.0
    if flip_y:
        y = -y
        side_sign = -side_sign
    y, z = clamp_feed_yz(y, z, side_sign=side_sign)
    return np.array([float(goal_x), y, z], dtype=np.float64), region_id

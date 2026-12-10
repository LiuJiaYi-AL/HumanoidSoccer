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

Coordinate mapping (this training env vs goalkeeper):
- Goalkeeper keeper-local frame: keeper at origin facing +x, goal at -x.
  Region ranges are (y_lateral, z_height). The aim-point x = 0.1 m is the
  keeper plane; in this env that becomes ``destination_depth`` along -y.
- This training env places the goal along -y at depth ``destination_depth``
  (default -5.0 m), so the goalmouth's lateral axis is **x** and the height
  axis is **z**. We therefore map goalkeeper y -> env x and goalkeeper z -> env z.

All ranges are in meters.
"""

from __future__ import annotations

from typing import Sequence

import torch

# Must match Humanoid-Goalkeeper AMP_STYLE_KEYS / command_ranges ids 0..5.
STYLE_NAMES: dict[int, str] = {
    0: "lefthand",
    1: "righthand",
    2: "leftjump",
    3: "rightjump",
    4: "leftstep",
    5: "rightstep",
}

# Height-reward family. Ground rollers (step) do not get a loft term;
# hand and jump share the ballistic launch reward but with their own dest z.
LOFT_FAMILY_STEP = 0
LOFT_FAMILY_HAND = 1
LOFT_FAMILY_JUMP = 2
LOFT_FAMILY_UNKNOWN = -1

REGION_LOFT_FAMILY: dict[int, int] = {
    0: LOFT_FAMILY_HAND,
    1: LOFT_FAMILY_HAND,
    2: LOFT_FAMILY_JUMP,
    3: LOFT_FAMILY_JUMP,
    4: LOFT_FAMILY_STEP,
    5: LOFT_FAMILY_STEP,
}

# Gaps between the three height bands (step max 0.3, hand min 0.4, jump min 1.2).
_STEP_Z_MAX = 0.35
_HAND_Z_MAX = 1.20


def loft_family_from_region_ids(region_ids: torch.Tensor) -> torch.Tensor:
    """Map region ids 0..5 to loft families. Unknown ids become ``-1``."""
    family = torch.full_like(region_ids, LOFT_FAMILY_UNKNOWN)
    for rid, fam in REGION_LOFT_FAMILY.items():
        family = torch.where(region_ids == rid, torch.full_like(family, fam), family)
    return family


def loft_family_from_height(height: torch.Tensor) -> torch.Tensor:
    """Classify a destination height into step / hand / jump."""
    family = torch.full(height.shape, LOFT_FAMILY_JUMP, dtype=torch.long, device=height.device)
    family = torch.where(height < _HAND_Z_MAX, torch.full_like(family, LOFT_FAMILY_HAND), family)
    family = torch.where(height < _STEP_Z_MAX, torch.full_like(family, LOFT_FAMILY_STEP), family)
    return family


def resolve_loft_family(region_ids: torch.Tensor, dest_z: torch.Tensor) -> torch.Tensor:
    """Prefer the sampled region id; fall back to dest height for rectangle mode."""
    family = loft_family_from_region_ids(region_ids)
    unknown = region_ids < 0
    if torch.any(unknown):
        family = family.clone()
        family[unknown] = loft_family_from_height(dest_z[unknown])
    return family


# Reward σ around each aim center. Height tightened after cross_rate saturated
# (was 0.70 / 0.80 / 0.60); lateral kept wide so aiming can improve next.
DEFAULT_HEIGHT_STD_STEP = 0.35
DEFAULT_HEIGHT_STD_HAND = 0.45
DEFAULT_HEIGHT_STD_JUMP = 0.35
DEFAULT_LATERAL_STD = 1.20

# Catch-window z used when region id is missing (rectangle mode).
_FAMILY_Z_BOUNDS: dict[int, tuple[float, float]] = {
    LOFT_FAMILY_STEP: (0.1, 0.3),
    LOFT_FAMILY_HAND: (0.4, 1.2),
    LOFT_FAMILY_JUMP: (1.2, 1.6),
}


def style_height_std(
    region_ids: torch.Tensor,
    dest_z: torch.Tensor,
    std_step: float = DEFAULT_HEIGHT_STD_STEP,
    std_hand: float = DEFAULT_HEIGHT_STD_HAND,
    std_jump: float = DEFAULT_HEIGHT_STD_JUMP,
) -> torch.Tensor:
    """Per-env height σ for step / hand / jump families."""
    family = resolve_loft_family(region_ids, dest_z)
    std = torch.full(dest_z.shape, float(std_hand), dtype=dest_z.dtype, device=dest_z.device)
    std = torch.where(family == LOFT_FAMILY_STEP, torch.full_like(std, float(std_step)), std)
    std = torch.where(family == LOFT_FAMILY_JUMP, torch.full_like(std, float(std_jump)), std)
    return std


def region_height_bounds(
    region_ids: torch.Tensor,
    dest_z: torch.Tensor,
    region_set: str = "train",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Catch-window ``(z_min, z_max)`` for each env.

    Known region ids use ``GOALKEEPER_GOAL_REGIONS``. Unknown ids (rectangle
    mode) fall back to the loft-family band around ``dest_z``.
    """
    z_min = torch.zeros_like(dest_z)
    z_max = torch.zeros_like(dest_z)
    known = torch.zeros(region_ids.shape, dtype=torch.bool, device=region_ids.device)
    if region_set in GOALKEEPER_GOAL_REGIONS:
        for rid, (_ymn, _ymx, zmn, zmx) in GOALKEEPER_GOAL_REGIONS[region_set].items():
            mask = region_ids == rid
            if torch.any(mask):
                z_min[mask] = zmn
                z_max[mask] = zmx
                known = known | mask
    unknown = ~known
    if torch.any(unknown):
        family = loft_family_from_height(dest_z)
        for fam, (zmn, zmx) in _FAMILY_Z_BOUNDS.items():
            mask = unknown & (family == fam)
            if torch.any(mask):
                z_min[mask] = zmn
                z_max[mask] = zmx
    return z_min, z_max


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

# (y_min, y_max, z_min, z_max) per region id 0..5.
# train = nominal width/height (replay classification windows).
# eval  = evalw/evalh (wider; still clamped off the forbidden gaps below).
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

# Gaps the replay pipeline (and the keeper) cannot use.
CHEST_Y_GAP = 0.2          # |y| < 0.2 and z in CHEST_Z is the torso
CHEST_Z = (0.3, 1.2)
Y_LIMIT = 1.5              # evaluation cap; curriculum max is about ±1.8 m
Z_LIMIT = (0.1, 1.8)       # below 0.1 is a ground roller; above 1.8 is too high


def clamp_feed_yz(
    y: torch.Tensor,
    z: torch.Tensor,
    side_sign: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push (y, z) out of the forbidden gaps the replay pipeline drops."""
    y = torch.clamp(y, min=-Y_LIMIT, max=Y_LIMIT)
    z = torch.clamp(z, min=Z_LIMIT[0], max=Z_LIMIT[1])
    in_chest = (y.abs() < CHEST_Y_GAP) & (z >= CHEST_Z[0]) & (z <= CHEST_Z[1])
    if side_sign is None:
        side_sign = torch.where(y >= 0.0, torch.ones_like(y), -torch.ones_like(y))
    y = torch.where(in_chest, side_sign * CHEST_Y_GAP, y)
    return y, z


def sample_goalkeeper_region_destination(
    env_ids: torch.Tensor,
    region_set: str,
    depth: float,
    depth_jitter: float,
    flip_lateral: bool,
    device: torch.device,
    jitter_scale: float = 0.0,
    style_ids: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample per-env destination points at keeper catch-window centers.

    Each env picks one style uniformly from ``style_ids`` (default: all six).
    The commanded aim point is that style's center. ``jitter_scale`` is an
    optional fraction of half a window (1.0 ≈ lateral ±0.4~0.5 m, height
    ±0.1~0.4 m); leave it at 0 so the policy learns discrete feeds instead
    of a filled rectangle. Points are then clamped into the region and out
    of the forbidden gaps.

    Returns
    -------
    destination
        ``[len(env_ids), 3]`` in the training env's local frame:
        ``[x_lateral, y_depth, z_height]`` where ``y_depth ≈ depth``.
    region_ids
        ``[len(env_ids)]`` int64 style ids in ``0..5``.
    """
    if region_set not in GOALKEEPER_GOAL_REGIONS:
        raise ValueError(f"unknown region_set {region_set!r}; expected 'train' or 'eval'")
    regions = GOALKEEPER_GOAL_REGIONS[region_set]
    n = int(env_ids.numel())
    if style_ids is None:
        allowed = tuple(sorted(regions.keys()))
    else:
        allowed = tuple(int(s) for s in style_ids)
        if not allowed:
            raise ValueError("style_ids must be non-empty")
        unknown = [s for s in allowed if s not in regions]
        if unknown:
            raise ValueError(f"style_ids {unknown} not in region_set {region_set!r}")
    allowed_t = torch.tensor(allowed, dtype=torch.long, device=device)
    picks = torch.randint(0, allowed_t.numel(), (n,), device=device)
    region_ids = allowed_t[picks]
    y_min = torch.zeros(n, device=device)
    y_max = torch.zeros(n, device=device)
    z_min = torch.zeros(n, device=device)
    z_max = torch.zeros(n, device=device)
    centers_y = torch.zeros(n, device=device)
    centers_z = torch.zeros(n, device=device)
    for rid, (ymn, ymx, zmn, zmx) in regions.items():
        mask = region_ids == rid
        y_min[mask] = ymn
        y_max[mask] = ymx
        z_min[mask] = zmn
        z_max[mask] = zmx
        cy, cz = AIM_CENTERS_YZ[rid]
        centers_y[mask] = cy
        centers_z[mask] = cz

    # Triangular in [-1, 1], peaked at 0, so most kicks aim near the center
    # while still covering about half a window of deviation.
    scale = max(0.0, float(jitter_scale))
    half_y = 0.5 * (y_max - y_min) * scale
    half_z = 0.5 * (z_max - z_min) * scale
    u_y = torch.rand(n, device=device) + torch.rand(n, device=device) - 1.0
    u_z = torch.rand(n, device=device) + torch.rand(n, device=device) - 1.0
    lateral = centers_y + u_y * half_y
    height = centers_z + u_z * half_z
    lateral = torch.minimum(torch.maximum(lateral, y_min), y_max)
    height = torch.minimum(torch.maximum(height, z_min), z_max)

    side_sign = torch.where(centers_y >= 0.0, torch.ones_like(centers_y), -torch.ones_like(centers_y))
    if flip_lateral:
        lateral = -lateral
        side_sign = -side_sign
    lateral, height = clamp_feed_yz(lateral, height, side_sign=side_sign)

    if depth_jitter > 0.0:
        depth_offset = (torch.rand(n, device=device) - 0.5) * (2.0 * depth_jitter)
    else:
        depth_offset = torch.zeros(n, device=device)
    depth_y = torch.full((n,), float(depth), device=device) + depth_offset
    destination = torch.stack([lateral, depth_y, height], dim=1)
    return destination, region_ids.to(dtype=torch.long)

"""Analyze a kicker checkpoint's recorded trajectories: how many kick styles,
and how many balls land inside the keeper's catch windows.

Usage:
    python scripts/analyze_kicker_ckpt.py <trajectories_dir>
"""
import sys, glob, os
import numpy as np
from collections import Counter

GOALKEEPER_GOAL_REGIONS = {
    "train": {
        0: (0.2, 1.2, 0.4, 1.2),    # lefthand
        1: (-1.2, -0.2, 0.4, 1.2),  # righthand
        2: (0.0, 1.0, 1.2, 1.6),    # leftjump
        3: (-1.0, 0.0, 1.2, 1.6),   # rightjump
        4: (0.2, 1.2, 0.1, 0.3),    # leftstep
        5: (-1.2, -0.2, 0.1, 0.3),  # rightstep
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
STYLE_NAMES = {0:"lefthand",1:"righthand",2:"leftjump",3:"rightjump",4:"leftstep",5:"rightstep"}
CHEST_Y_GAP = 0.2
CHEST_Z = (0.3, 1.2)
Y_LIMIT = 1.5
Z_LIMIT = (0.1, 1.8)


def in_windows(x, z, region_set):
    regions = GOALKEEPER_GOAL_REGIONS[region_set]
    hits = []
    for rid, (ymn, ymx, zmn, zmx) in regions.items():
        if ymn <= x <= ymx and zmn <= z <= zmx:
            hits.append(rid)
    return hits


def reached_goal_plane(p, dest_y=-5.0):
    y = p[:, 1]
    signs = y > dest_y
    idx_arr = np.where(~signs)[0]
    if len(idx_arr) == 0:
        return None
    i = idx_arr[0]
    if i == 0:
        return None
    y0, y1 = y[i - 1], y[i]
    if abs(y1 - y0) < 1e-9:
        return None
    alpha = (dest_y - y0) / (y1 - y0)
    x0, x1 = p[i - 1, 0], p[i, 0]
    z0, z1 = p[i - 1, 2], p[i, 2]
    cx = x0 + alpha * (x1 - x0)
    cz = z0 + alpha * (z1 - z0)
    return (cx, dest_y, cz)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "logs/rsl_rl/g1_flat/2026-11-03_22-44-35_point/trajectories"
    files = sorted(glob.glob(os.path.join(d, "serve_*.npz")))
    total = 0
    reached = 0
    no_reach = 0
    win_train = Counter()
    win_eval = Counter()
    in_train = 0
    in_eval = 0
    region_of_serve = Counter()
    miss_reason = Counter()
    crossings = []
    for f in files:
        d_ = np.load(f)
        p = d_["ball_pos_local"]
        total += 1
        region_of_serve[int(d_["goal_region"])] += 1
        c = reached_goal_plane(p)
        if c is None:
            no_reach += 1
            continue
        reached += 1
        x, z = c[0], c[2]
        crossings.append((x, z, int(d_["goal_region"])))
        ht = in_windows(x, z, "train")
        he = in_windows(x, z, "eval")
        if ht:
            in_train += 1
            for h in ht:
                win_train[h] += 1
        if he:
            in_eval += 1
            for h in he:
                win_eval[h] += 1
        if not he:
            if abs(x) > Y_LIMIT:
                miss_reason["out_of_x"] += 1
            elif z < Z_LIMIT[0]:
                miss_reason["too_low"] += 1
            elif z > Z_LIMIT[1]:
                miss_reason["too_high"] += 1
            elif abs(x) < CHEST_Y_GAP and CHEST_Z[0] <= z <= CHEST_Z[1]:
                miss_reason["chest_gap"] += 1
            else:
                miss_reason["other"] += 1

    print(f"=== Total recorded serves: {total} ===")
    print(f"serve region distribution (commanded): {dict(sorted(region_of_serve.items()))}")
    print(f"  named: {[(STYLE_NAMES[r], c) for r,c in sorted(region_of_serve.items())]}")
    print(f"reached goal plane (y=-5): {reached} ({100*reached/total:.1f}%)")
    print(f"did NOT reach goal plane: {no_reach} ({100*no_reach/total:.1f}%)")
    print()
    print(f"=== Crossing inside keeper catch windows ===")
    print(f"in TRAIN windows (replay): {in_train} ({100*in_train/max(reached,1):.1f}% of reached, {100*in_train/total:.1f}% of total)")
    print(f"in EVAL windows (evalw/evalh): {in_eval} ({100*in_eval/max(reached,1):.1f}% of reached, {100*in_eval/total:.1f}% of total)")
    print(f"train window hit counts: {dict(sorted(win_train.items()))}")
    print(f"  named: {[(STYLE_NAMES[r], c) for r,c in sorted(win_train.items())]}")
    print(f"eval window hit counts: {dict(sorted(win_eval.items()))}")
    print(f"  named: {[(STYLE_NAMES[r], c) for r,c in sorted(win_eval.items())]}")
    print(f"miss reasons (eval): {dict(sorted(miss_reason.items()))}")
    # crossing stats
    if crossings:
        cx = np.array([c[0] for c in crossings])
        cz = np.array([c[1] for c in crossings])
        print()
        print(f"=== Crossing (x,z) at goal plane stats ===")
        print(f"x (lateral): min={cx.min():.3f} med={np.median(cx):.3f} max={cx.max():.3f} mean={cx.mean():.3f}")
        print(f"z (height):  min={cz.min():.3f} med={np.median(cz):.3f} max={cz.max():.3f} mean={cz.mean():.3f}")


if __name__ == "__main__":
    main()

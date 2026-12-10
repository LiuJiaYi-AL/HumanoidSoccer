"""Check whether any single motion contains MULTIPLE leg-swing peaks
(which would look like two kicks within one continuous motion),
vs the double-kick being caused by motion resampling.

For each motion we look at the kicking foot's horizontal speed over time and
count how many distinct 'fast swing' bursts there are (speed > 0.5 * max_speed),
separated by slow periods. We also report the foot z trajectory to see if the
foot comes down to ball height more than once.
"""
import glob
import os
import numpy as np
import matplotlib.pyplot as plt


def identify_kick_foot(bp, blv):
    T, B, _ = bp.shape
    sxy = np.linalg.norm(blv[..., :2], axis=-1)
    feet = [i for i in range(B) if bp[:, i, 2].min() < 0.15]
    if not feet:
        return None
    return max(feet, key=lambda i: sxy[:, i].max())


def count_swing_bursts(speed_xy, fast_thresh):
    """Count distinct bursts where speed > fast_thresh, separated by slow periods."""
    fast = speed_xy > fast_thresh
    bursts = 0
    in_burst = False
    gap = 0
    for v in fast:
        if v:
            if not in_burst:
                bursts += 1
                in_burst = True
            gap = 0
        else:
            gap += 1
            if gap > 5:  # need >5 consecutive slow frames to separate bursts
                in_burst = False
    return bursts


def main():
    files = sorted(glob.glob("motions/soccer-standard/*.npz")) + sorted(glob.glob("motions/soccer-stylized/*.npz"))

    summary = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        bp = np.asarray(d["body_pos_w"])
        blv = np.asarray(d["body_lin_vel_w"])
        kick_leg = str(d["kick_leg"].item()).strip().lower() if "kick_leg" in d.files else "?"
        T = bp.shape[0]

        foot_idx = identify_kick_foot(bp, blv)
        if foot_idx is None:
            continue
        foot_pos = bp[:, foot_idx, :]
        foot_vel = blv[:, foot_idx, :]
        foot_speed_xy = np.linalg.norm(foot_vel[:, :2], axis=-1)
        foot_z = foot_pos[:, 2]

        fast_thresh = 0.5 * foot_speed_xy.max()
        bursts = count_swing_bursts(foot_speed_xy, fast_thresh)

        # how many times does foot z dip below ball height (0.22 = 2*radius)?
        low = foot_z < 0.22
        # count distinct low periods
        low_bursts = 0
        in_low = False
        gap = 0
        for v in low:
            if v:
                if not in_low:
                    low_bursts += 1
                    in_low = True
                gap = 0
            else:
                gap += 1
                if gap > 5:
                    in_low = False

        summary.append((os.path.basename(f), kick_leg, T, T * 0.02, bursts, low_bursts,
                        foot_speed_xy.max()))
        print(f"{os.path.basename(f):45s} leg={kick_leg:5s} len={T:3d}f={T*0.02:4.1f}s  "
              f"max_sxy={foot_speed_xy.max():.2f}  swing_bursts={bursts}  low_z_bursts={low_bursts}")

    # Plot foot speed + z for motions that have >1 burst (suspicious) and a couple normal ones
    suspicious = [s for s in summary if s[4] > 1 or s[5] > 1]
    print(f"\n=== Motions with >1 swing burst or >1 low-z burst: {len(suspicious)} / {len(summary)} ===")
    for s in suspicious:
        print(f"  {s[0]}  leg={s[1]} bursts={s[4]} low_bursts={s[5]}")

    # Plot a few: first 2 normal + all suspicious
    to_plot = []
    for s in summary:
        if s[4] > 1 or s[5] > 1:
            to_plot.append(s[0])
    for s in summary[:2]:
        if s[0] not in to_plot:
            to_plot.insert(0, s[0])

    if not to_plot:
        print("No suspicious motions; plotting first 4 normal motions instead.")
        to_plot = [s[0] for s in summary[:4]]

    fig, axes = plt.subplots(len(to_plot), 1, figsize=(12, 3 * len(to_plot)), squeeze=False)
    for ax, fname in zip(axes[:, 0], to_plot):
        d = np.load(f"motions/{'soccer-standard' if 'soccer' in fname else 'soccer-stylized'}/{fname}", allow_pickle=True)
        bp = np.asarray(d["body_pos_w"]); blv = np.asarray(d["body_lin_vel_w"])
        foot_idx = identify_kick_foot(bp, blv)
        foot_speed_xy = np.linalg.norm(blv[:, foot_idx, :2], axis=-1)
        foot_z = bp[:, foot_idx, 2]
        t = np.arange(bp.shape[0]) * 0.02
        ax2 = ax.twinx()
        ax.plot(t, foot_speed_xy, "b-", label="foot speed_xy (m/s)")
        ax2.plot(t, foot_z, "r-", label="foot z (m)", alpha=0.7)
        ax.axhline(0.5 * foot_speed_xy.max(), color="b", ls="--", alpha=0.4, label="fast threshold")
        ax2.axhline(0.22, color="r", ls="--", alpha=0.4, label="ball height (2r)")
        ax.set_title(f"{fname}  (bursts shown above)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("speed_xy (m/s)", color="b")
        ax2.set_ylabel("foot z (m)", color="r")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    out = "motion_swing_peaks.png"
    plt.savefig(out, dpi=110)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

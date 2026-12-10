"""Analyze a kick motion .npz (robot-native body order, no body_names needed).

Identifies feet/torso/pelvis by behavior, then reports candidate contact frames
and the implied fixed ball placement (local, relative to torso frame 0).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("motion", type=Path)
    ap.add_argument("--ball-radius", type=float, default=0.11)
    ap.add_argument("--out", type=Path, default=Path("/tmp/motion_analysis.png"))
    args = ap.parse_args()

    data = np.load(args.motion, allow_pickle=True)
    print("keys:", list(data.files))
    fps = float(np.asarray(data["fps"]).item())
    bp = np.asarray(data["body_pos_w"])      # [T, B, 3]
    bv = np.asarray(data["body_lin_vel_w"])  # [T, B, 3]
    T, B, _ = bp.shape
    t = np.arange(T) / fps
    print(f"fps={fps}  T={T}  bodies={B}")
    print(f"kick_leg = {data['kick_leg'] if 'kick_leg' in data.files else 'N/A'}")

    z = bp[..., 2]
    speed_xy = np.linalg.norm(bv[..., :2], axis=-1)
    speed_3d = np.linalg.norm(bv, axis=-1)

    print(f"\n{'body':>4}{'min_z':>9}{'mean_z':>9}{'max_z':>9}{'max_sxy':>9}{'max_s3d':>9}{'mean_x':>9}{'mean_y':>9}")
    stats = []
    for i in range(B):
        s = dict(i=i, min_z=float(z[:, i].min()), mean_z=float(z[:, i].mean()),
                 max_z=float(z[:, i].max()), max_sxy=float(speed_xy[:, i].max()),
                 max_s3d=float(speed_3d[:, i].max()),
                 mean_x=float(bp[:, i, 0].mean()), mean_y=float(bp[:, i, 1].mean()))
        stats.append(s)
        print(f"{i:>4}{s['min_z']:>9.4f}{s['mean_z']:>9.4f}{s['max_z']:>9.4f}"
              f"{s['max_sxy']:>9.4f}{s['max_s3d']:>9.4f}{s['mean_x']:>9.4f}{s['mean_y']:>9.4f}")

    # Feet: bodies whose min z is near ground (< 0.15). Torso/pelvis: highest mean z.
    feet = [s for s in stats if s["min_z"] < 0.15]
    high = sorted(stats, key=lambda s: -s["mean_z"])
    print(f"\nfeet candidates (min_z<0.15): {[s['i'] for s in feet]}")
    print(f"highest bodies: {[(s['i'], round(s['mean_z'],3)) for s in high[:5]]}")

    # kicking foot = foot with max horizontal swing speed
    kick = max(feet, key=lambda s: s["max_sxy"])
    stand = min(feet, key=lambda s: s["max_sxy"]) if len(feet) > 1 else feet[0]
    print(f"\nkicking foot  = body {kick['i']} (max_sxy={kick['max_sxy']:.3f})")
    print(f"stance foot   = body {stand['i']} (max_sxy={stand['max_sxy']:.3f})")

    # anchor = highest stable body (torso); pelvis = 2nd highest
    anchor_i = high[0]["i"]
    pelvis_i = high[1]["i"] if len(high) > 1 else anchor_i
    print(f"anchor (torso?)= body {anchor_i} (mean_z={high[0]['mean_z']:.3f})")
    print(f"pelvis?       = body {pelvis_i} (mean_z={high[1]['mean_z']:.3f})" if len(high) > 1 else "")

    r = args.ball_radius
    reach_z = 2.0 * r

    def report(name, fi):
        pos = bp[:, fi, :]
        vel = bv[:, fi, :]
        fz = pos[:, 2]
        sxy = np.linalg.norm(vel[:, :2], axis=-1)
        s3d = np.linalg.norm(vel, axis=-1)
        xy = pos[:, :2]
        print(f"\n=== {name} (body {fi}) ===")
        print(f"  z min={fz.min():.4f} @f{fz.argmin()} (t={t[fz.argmin()]:.3f}s)")
        print(f"  |xy vel| max={sxy.max():.4f} @f{sxy.argmax()} (t={t[sxy.argmax()]:.3f}s)")
        print(f"  |3d vel| max={s3d.max():.4f} @f{s3d.argmax()} (t={t[s3d.argmax()]:.3f}s)")
        reachable = np.nonzero(fz <= reach_z)[0]
        print(f"  frames z<=2r({reach_z:.3f}): n={len(reachable)}"
              + (f" [{reachable.min()}..{reachable.max()}]" if len(reachable) else ""))
        cands = {}
        if len(reachable):
            cands["A z<=2r & max|3d vel|"] = int(reachable[int(s3d[reachable].argmax())])
            cands["B z<=2r & max|xy vel|"] = int(reachable[int(sxy[reachable].argmax())])
            cands["E z<=2r & max x-vel (forward)"] = int(reachable[int(vel[reachable, 0].argmax())])
        cands["C lowest z"] = int(fz.argmin())
        cands["D max|xy vel| (any z)"] = int(sxy.argmax())
        anchor0 = bp[0, anchor_i, :2]
        print(f"  anchor(body{anchor_i}) frame0 xy = ({anchor0[0]:.4f},{anchor0[1]:.4f})")
        print(f"  pelvis(body{pelvis_i}) frame0 xy = ({bp[0,pelvis_i,0]:.4f},{bp[0,pelvis_i,1]:.4f})")
        print(f"  {name} frame0 xy = ({xy[0,0]:.4f},{xy[0,1]:.4f})")
        print(f"  {'method':<32}{'f':>5}{'t':>7}{'z':>8}{'sxy':>8}{'foot_local':>22}{'ball=foot-anchor0':>26}")
        for k, f in cands.items():
            fl = xy[f] - anchor0
            print(f"  {k:<32}{f:>5}{t[f]:>7.3f}{fz[f]:>8.4f}{sxy[f]:>8.4f}"
                  f"  ({fl[0]:+.4f},{fl[1]:+.4f})  ({fl[0]:+.4f},{fl[1]:+.4f})")
        return dict(fz=fz, sxy=sxy, s3d=s3d, xy=xy, cands=cands,
                    anchor0=anchor0, anchor_c=bp[:, anchor_i, :2],
                    pelvis_xy=bp[:, pelvis_i, :2])

    kf = report("kicking foot", kick["i"])
    sf = report("stance foot", stand["i"])

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax = axes[0]
    ax.plot(t, kf["fz"], label=f"kicking foot z (b{kick['i']})", color="C0")
    ax.plot(t, sf["fz"], label=f"stance foot z (b{stand['i']})", color="C1")
    ax.axhline(reach_z, color="k", ls="--", lw=0.8, label=f"2r={reach_z:.3f}")
    ax.axhline(r, color="0.6", ls=":", lw=0.8, label=f"r={r:.3f}")
    for k, f in kf["cands"].items():
        c = "C3" if k.startswith("A") else "C4" if k.startswith("B") else "C2" if k.startswith("C") else "C5" if k.startswith("D") else "C6"
        ax.axvline(t[f], color=c, lw=0.8, alpha=0.7, label=k)
    ax.set_ylabel("foot z (m)"); ax.legend(fontsize=7, ncol=2, loc="upper right"); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t, kf["sxy"], label="kicking |xy vel|", color="C0")
    ax.plot(t, sf["sxy"], label="stance |xy vel|", color="C1")
    for k, f in kf["cands"].items():
        c = "C3" if k.startswith("A") else "C4" if k.startswith("B") else "C2" if k.startswith("C") else "C5" if k.startswith("D") else "C6"
        ax.axvline(t[f], color=c, lw=0.8, alpha=0.7)
    ax.set_ylabel("foot horiz speed (m/s)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(t, kf["xy"][:, 0] - kf["anchor0"][0], label="kick foot x(local)", color="C0")
    ax.plot(t, kf["xy"][:, 1] - kf["anchor0"][1], label="kick foot y(local)", color="C0", ls="--")
    ax.plot(t, sf["xy"][:, 0] - sf["anchor0"][0], label="stance foot x(local)", color="C1")
    ax.plot(t, sf["xy"][:, 1] - sf["anchor0"][1], label="stance foot y(local)", color="C1", ls="--")
    ax.plot(t, kf["anchor_c"][:, 0] - kf["anchor0"][0], label=f"anchor b{anchor_i} x(local)", color="k", lw=1.5)
    ax.plot(t, kf["anchor_c"][:, 1] - kf["anchor0"][1], label=f"anchor b{anchor_i} y(local)", color="k", lw=1.5, ls="--")
    ax.plot(t, kf["pelvis_xy"][:, 0] - kf["anchor0"][0], label=f"pelvis b{pelvis_i} x(local)", color="0.5", lw=1.2)
    for k, f in kf["cands"].items():
        c = "C3" if k.startswith("A") else "C4" if k.startswith("B") else "C2" if k.startswith("C") else "C5" if k.startswith("D") else "C6"
        ax.axvline(t[f], color=c, lw=0.8, alpha=0.7)
    ax.set_ylabel("xy (local, m)"); ax.set_xlabel("time (s)")
    ax.legend(fontsize=7, ncol=2, loc="best"); ax.grid(alpha=0.3)

    fig.suptitle(args.motion.name + f"   (kick body {kick['i']}, anchor body {anchor_i})")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.out, dpi=120)
    print(f"\nsaved plot -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

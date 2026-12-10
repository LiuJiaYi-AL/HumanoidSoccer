"""Extract scalar metrics from a TensorBoard event file (or a directory of them).

Usage:
    python scripts/inspect_tb.py <run_dir> [--out csv] [--prefix tag_prefix]

Outputs a summary of available tags, the first/last value, and min/max for the
key reward / training metrics. Also dumps all scalars to CSV if --out is given.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from tensorboard.backend.event_processing import event_accumulator


def collect_event_files(run_dir: Path) -> list[Path]:
    files = []
    for p in run_dir.rglob("*"):
        if p.is_file() and p.name.startswith("events.out.tfevents"):
            files.append(p)
    return sorted(files, key=lambda f: f.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="csv output path")
    ap.add_argument("--prefix", default="", help="only tags starting with this")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="if >0, downsample to this many rows per tag (uniform)")
    args = ap.parse_args()

    files = collect_event_files(args.run_dir)
    if not files:
        print(f"No event files under {args.run_dir}", file=sys.stderr)
        return 1

    ea = event_accumulator.EventAccumulator(
        str(args.run_dir),
        size_guidance={
            event_accumulator.SCALARS: 0,  # 0 = all
            event_accumulator.TENSORS: 0,
            event_accumulator.HISTOGRAMS: 0,
        },
    )
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    if args.prefix:
        tags = [t for t in tags if t.startswith(args.prefix)]
    tags.sort()

    print(f"Run dir : {args.run_dir}")
    print(f"Events  : {len(files)} file(s)")
    for f in files:
        print(f"  - {f.name}  ({f.stat().st_size/1e6:.2f} MB)")
    print(f"Scalar tags: {len(tags)}")
    for t in tags:
        print(f"  {t}")

    print()
    print("=" * 100)
    print(f"{'tag':<60} {'n':>7} {'first':>12} {'last':>12} {'min':>12} {'max':>12}")
    print("=" * 100)

    all_rows: dict[str, list] = {}
    for t in tags:
        events = ea.Scalars(t)
        n = len(events)
        if n == 0:
            continue
        steps = [e.step for e in events]
        vals = [e.value for e in events]
        all_rows[t] = (steps, vals)
        print(f"{t:<60} {n:>7} {vals[0]:>12.4g} {vals[-1]:>12.4g} "
              f"{min(vals):>12.4g} {max(vals):>12.4g}")

    if args.out:
        with args.out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tag", "step", "value"])
            for t, (steps, vals) in all_rows.items():
                for s, v in zip(steps, vals):
                    w.writerow([t, s, v])
        print(f"\nWrote CSV -> {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

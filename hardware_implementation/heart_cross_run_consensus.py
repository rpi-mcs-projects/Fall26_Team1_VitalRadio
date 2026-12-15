#!/usr/bin/env python3
"""
heart_cross_run_consensus.py

Cross-run radar heart-rate consensus selector.

Reads outputs from heart_persistent_selector_h5.py, including text files
written by Windows PowerShell Tee-Object (often UTF-16).

Ground truth / EKG is NOT used for selection.
"""

import argparse
import re
import statistics
from pathlib import Path

CLUSTER_RE = re.compile(
    r"^\s*(\d+):\s*"
    r"([0-9.]+)\s*BPM\s*\|\s*"
    r"windows=(\d+)/(\d+)\s*\|\s*"
    r"persistence=([0-9.]+)%\s*\|\s*"
    r"streak=(\d+)\s*\|\s*"
    r"rank score=([0-9.]+)\s*\|\s*"
    r"spread=([0-9.]+)\s*BPM"
)


def read_text_auto(path):
    """Read UTF-8 or PowerShell UTF-16 output automatically."""
    raw = Path(path).read_bytes()

    # BOM checks first.
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")

    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")

    # PowerShell UTF-16LE without a BOM can contain many NUL bytes.
    if raw[:500].count(b"\x00") > 20:
        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError:
            pass

    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue

    return raw.decode("utf-8", errors="ignore")


def parse_clusters(path, top_n=8):
    clusters = []
    text = read_text_auto(path)

    for line in text.splitlines():
        m = CLUSTER_RE.search(line)
        if not m:
            continue

        rank = int(m.group(1))
        if rank > top_n:
            continue

        clusters.append(
            {
                "rank": rank,
                "bpm": float(m.group(2)),
                "windows_hit": int(m.group(3)),
                "windows_total": int(m.group(4)),
                "persistence": float(m.group(5)),
                "streak": int(m.group(6)),
                "rank_score": float(m.group(7)),
                "spread": float(m.group(8)),
            }
        )

    if not clusters:
        raise ValueError(
            f"No persistent cluster lines were found in:\n{path}\n\n"
            "Check the file with:\n"
            f'  Get-Content "{path}" | Select-String "BPM.*windows="\n'
        )

    return clusters


def build_consensus_groups(all_runs, tolerance):
    seeds = [c for clusters in all_runs for c in clusters]
    groups = []

    for seed in seeds:
        center = seed["bpm"]
        members = []

        for run_idx, clusters in enumerate(all_runs):
            eligible = [c for c in clusters if abs(c["bpm"] - center) <= tolerance]
            if not eligible:
                continue

            best = min(
                eligible,
                key=lambda c: (
                    abs(c["bpm"] - center),
                    -c["streak"],
                    -c["persistence"],
                    c["spread"],
                ),
            )
            m = dict(best)
            m["run_idx"] = run_idx
            members.append(m)

        if not members:
            continue

        center = statistics.median(m["bpm"] for m in members)

        final_members = []
        for run_idx, clusters in enumerate(all_runs):
            eligible = [c for c in clusters if abs(c["bpm"] - center) <= tolerance]
            if not eligible:
                continue

            best = min(
                eligible,
                key=lambda c: (
                    abs(c["bpm"] - center),
                    -c["streak"],
                    -c["persistence"],
                    c["spread"],
                ),
            )
            m = dict(best)
            m["run_idx"] = run_idx
            final_members.append(m)

        bpms = [m["bpm"] for m in final_members]

        g = {
            "members": final_members,
            "run_count": len(final_members),
            "median_bpm": statistics.median(bpms),
            "mean_bpm": statistics.mean(bpms),
            "between_run_std": statistics.pstdev(bpms) if len(bpms) > 1 else 999.0,
            "avg_persistence": statistics.mean(m["persistence"] for m in final_members),
            "avg_streak": statistics.mean(m["streak"] for m in final_members),
            "avg_rank_score": statistics.mean(m["rank_score"] for m in final_members),
            "avg_local_spread": statistics.mean(m["spread"] for m in final_members),
        }

        duplicate = any(
            x["run_count"] == g["run_count"]
            and abs(x["median_bpm"] - g["median_bpm"]) < 0.5
            for x in groups
        )

        if not duplicate:
            groups.append(g)

    return groups


def sort_key(g):
    return (
        -g["run_count"],
        -g["avg_streak"],
        -g["avg_persistence"],
        g["between_run_std"],
        g["avg_local_spread"],
        -g["avg_rank_score"],
    )


def print_group(g, idx, total_runs):
    print(f"\nConsensus group {idx}")
    print("-" * 60)
    print(f"Runs represented      : {g['run_count']}/{total_runs}")
    print(f"Median BPM            : {g['median_bpm']:.2f}")
    print(f"Mean BPM              : {g['mean_bpm']:.2f}")
    print(f"Between-run std       : {g['between_run_std']:.2f} BPM")
    print(f"Average persistence   : {g['avg_persistence']:.1f}%")
    print(f"Average streak        : {g['avg_streak']:.2f} windows")
    print(f"Average local spread  : {g['avg_local_spread']:.2f} BPM")
    print("Members:")

    for m in sorted(g["members"], key=lambda x: x["run_idx"]):
        print(
            f"  Run {m['run_idx'] + 1}: "
            f"{m['bpm']:.2f} BPM | "
            f"persistence={m['persistence']:.1f}% | "
            f"streak={m['streak']} | "
            f"rank={m['rank']} | "
            f"spread={m['spread']:.2f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--show-groups", type=int, default=8)
    args = parser.parse_args()

    if len(args.files) < 2:
        raise SystemExit("Use at least two run output files.")

    all_runs = []

    print("\n" + "=" * 60)
    print("CROSS-RUN HEART-RATE CONSENSUS")
    print("=" * 60)
    print(f"Tolerance: +/- {args.tolerance:.1f} BPM")
    print(f"Top clusters considered per run: {args.top_n}")
    print("Ground truth used for selection: NO")

    for i, filename in enumerate(args.files):
        clusters = parse_clusters(filename, args.top_n)
        all_runs.append(clusters)

        print(f"\nRun {i + 1}: {Path(filename).name}")
        for c in clusters:
            print(
                f"  #{c['rank']}: {c['bpm']:.2f} BPM | "
                f"persistence={c['persistence']:.1f}% | "
                f"streak={c['streak']}"
            )

    groups = build_consensus_groups(all_runs, args.tolerance)

    if not groups:
        raise SystemExit("No consensus groups could be formed.")

    groups.sort(key=sort_key)

    print("\n" + "=" * 60)
    print("RANKED CROSS-RUN GROUPS")
    print("=" * 60)

    for i, g in enumerate(groups[:args.show_groups], 1):
        print_group(g, i, len(args.files))

    best = groups[0]

    print("\n" + "=" * 60)
    print("FINAL RADAR HEART-RATE RESULT")
    print("=" * 60)
    print(f"Selected runs represented : {best['run_count']}/{len(args.files)}")
    print(f"Final radar HR (median)   : {best['median_bpm']:.2f} BPM")
    print(f"Cross-run mean            : {best['mean_bpm']:.2f} BPM")
    print(f"Cross-run std             : {best['between_run_std']:.2f} BPM")
    print(f"Average persistence       : {best['avg_persistence']:.1f}%")
    print(f"Average streak            : {best['avg_streak']:.2f} windows")
    print("=" * 60)


if __name__ == "__main__":
    main()

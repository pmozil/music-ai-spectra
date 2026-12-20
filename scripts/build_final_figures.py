#!/usr/bin/env python3
"""Build fig_final_checks.pdf/.png for the final report from results/2026-12-19.

(a) principal angles between stacked-SVD bases, by index: human vs human,
    AI vs AI and human vs AI halves (mean and range over the repeats);
(b) r90 per generator, all clips and clips without silence (median and IQR).
Run: python scripts/build_final_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"within_human": "#1f6fb2", "within_ai": "#d35400", "between": "#7b3fa0"}
LABELS = {"within_human": "human vs human", "within_ai": "AI vs AI", "between": "human vs AI"}
ORDER = ["human", "audioldm2", "mustango", "musicldm", "MusicGen_medium", "stable_audio_open"]
NAMES = {"human": "human", "audioldm2": "AudioLDM2", "mustango": "Mustango",
         "musicldm": "MusicLDM", "MusicGen_medium": "Music-\nGen", "stable_audio_open": "Stable\nAudio Open"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results/2026-12-19"))
    ap.add_argument("--output", type=Path, default=Path("fig_final_checks"))
    args = ap.parse_args()

    angles = pd.read_csv(args.results_dir / "subspace_stability" / "subspace_stability_angles.csv")
    angles = angles[angles["repeat"] > 0].copy()
    angles["kind"] = angles["comparison"].where(angles["comparison"].str.startswith("within"), "between")
    clips = pd.read_csv(args.results_dir / "rank_energy" / "silence_check.csv")
    clips["group"] = np.where(clips["label"].eq(0), "human", clips["generator"])
    clips["silent"] = clips["silent_frame_frac"] > 0.05

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) principal angle profile: per repeat, mean over comparisons of that kind; then mean and range
    per_rep = angles.groupby(["kind", "repeat", "principal_component"])["angle_deg"].mean().reset_index()
    for kind in ("within_human", "within_ai", "between"):
        g = per_rep[per_rep["kind"].eq(kind)].groupby("principal_component")["angle_deg"]
        idx = g.mean().index.to_numpy()
        ax1.fill_between(idx, g.min(), g.max(), color=COLORS[kind], alpha=0.18, linewidth=0)
        ax1.plot(idx, g.mean(), "o-", ms=3, lw=1.5, color=COLORS[kind], label=LABELS[kind])
    ax1.set_xlabel("principal angle index $i$ (rank-16 bases)")
    ax1.set_ylabel(r"angle $\theta_i$ (degrees)")
    ax1.set_title("(a) stacked-SVD bases, same-size halves (5 repeats)")
    ax1.set_xticks([1, 4, 8, 12, 16])
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(alpha=0.25, lw=0.5)

    # (b) r90 per generator, median with IQR
    x = np.arange(len(ORDER))
    for offset, (subset, label, face) in enumerate(
            [(clips, "all clips", None), (clips[~clips["silent"]], "without silent clips", "white")]):
        q = subset.groupby("group")["r90"].quantile([0.25, 0.5, 0.75]).unstack().reindex(ORDER)
        xs = x + (offset - 0.5) * 0.28
        ax2.errorbar(xs, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], fmt="o", ms=5,
                     color="#1f6fb2", mfc=face or "#1f6fb2", mew=1.5, capsize=2, lw=1, label=label)
    ax2.set_yscale("log")
    ax2.set_yticks([1, 3, 10, 30, 100])
    ax2.set_yticklabels(["1", "3", "10", "30", "100"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([NAMES[g] for g in ORDER], rotation=0)
    ax2.set_ylabel("r90 (components for 90% energy)")
    ax2.set_title("(b) r90 per clip: median and IQR")
    ax2.legend(frameon=False, loc="lower left")
    ax2.grid(alpha=0.25, lw=0.5, axis="y")

    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".pdf"))
    fig.savefig(args.output.with_suffix(".png"), dpi=220)
    print(f"Saved {args.output.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

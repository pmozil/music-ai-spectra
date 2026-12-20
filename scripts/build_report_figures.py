#!/usr/bin/env python3
"""Build fig_results (feature groups, unseen generators, rank sweep) from result CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', type=Path, default=Path('results/2026-11-30'))
    ap.add_argument('--project-root', type=Path, default=Path('.'))
    args = ap.parse_args()
    results = args.results_dir
    root = args.project_root

    ablation = pd.read_csv(results / 'ablation' / 'feature_ablation.csv').set_index('model')
    logo = pd.read_csv(results / 'leave_one_generator_out' / 'leave_one_generator_out.csv').set_index('held_out_generator')
    ranks = pd.read_csv(results / 'rank_sweep' / 'rank_sweep_metrics.csv')

    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })

    # Dedicated rank-sweep plot.
    rank_dir = results / 'rank_sweep'
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    for method, marker in [('exact', 'o'), ('randomized', 's')]:
        sub = ranks[ranks['method'].eq(method)].sort_values('rank')
        ax.plot(sub['rank'], sub['accuracy'], marker=marker, linewidth=1.5,
                markersize=4, label=method.capitalize())
    ax.set_title('SVD rank sweep (window rank = 32)')
    ax.set_xlabel('Global rank k')
    ax.set_ylabel('Test accuracy')
    rank_ticks = sorted(ranks['rank'].unique())
    ax.set_xticks(rank_ticks)
    ax.set_ylim(0.88, 0.905)
    ax.grid(True, axis='y', alpha=.25)
    ax.legend(frameon=False, loc='lower right')
    auc_min, auc_max = ranks['roc_auc'].min(), ranks['roc_auc'].max()
    ax.text(.02, .97, f"n = {int(ranks['n_test'].max()):,}; AUC = {auc_min:.3f}–{auc_max:.3f}",
            transform=ax.transAxes, ha='left', va='top', fontsize=7)
    fig.savefig(rank_dir / 'rank_sweep.pdf', bbox_inches='tight')
    fig.savefig(rank_dir / 'rank_sweep.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Three-panel figure referenced by the report.
    fig, axes = plt.subplots(1, 3, figsize=(15.6/2.54, 5.5/2.54),
                             gridspec_kw={'width_ratios': [1.45, 1.15, 1.05]})

    ax = axes[0]
    plot_models = [
        ('local_svd_values_only', 'Values'),
        ('local_svd_vectors_only', 'Vectors'),
        ('local_svd_window_angles_only', 'Window angles'),
        ('local_svd_all_features', 'All local'),
        ('local_svd_all_features_gmm', 'All local (GMM)'),
        ('knn_human_vs_ai_class_spaces_crossfit', 'Stacked KNN'),
        ('knn_class_spaces_plus_singular_vectors_and_pairs', 'Stacked + pair'),
    ]
    y = np.arange(len(plot_models))
    vals = np.array([ablation.loc[k, 'balanced_accuracy'] for k, _ in plot_models])
    lo = np.array([ablation.loc[k, 'balanced_accuracy_ci95_low'] for k, _ in plot_models])
    hi = np.array([ablation.loc[k, 'balanced_accuracy_ci95_high'] for k, _ in plot_models])
    ax.errorbar(vals, y, xerr=np.vstack([vals-lo, hi-vals]), fmt='o', capsize=2.2,
                markersize=3.6, linewidth=1.1)
    ax.axvline(.5, color='0.5', linestyle=':', linewidth=.8)
    ax.set_yticks(y, [name for _, name in plot_models])
    ax.invert_yaxis()
    ax.set_xlim(.5, 1.0)
    ax.set_xlabel('Balanced accuracy')
    ax.set_title('(a) Feature ablation')
    ax.grid(True, axis='x', alpha=.2)

    ax = axes[1]
    gen_order = ['MusicGen_medium', 'audioldm2', 'musicldm', 'mustango', 'stable_audio_open']
    gen_labels = ['MusicGen', 'AudioLDM2', 'MusicLDM', 'Mustango', 'Stable Audio']
    lg = logo.loc[gen_order]
    y = np.arange(len(gen_order))
    vals = lg['balanced_accuracy'].to_numpy()
    lo = lg['balanced_accuracy_ci95_low'].to_numpy()
    hi = lg['balanced_accuracy_ci95_high'].to_numpy()
    ax.errorbar(vals, y, xerr=np.vstack([vals-lo, hi-vals]), fmt='o', capsize=2.2,
                markersize=3.6, linewidth=1.1)
    ax.axvline(.5, color='0.5', linestyle=':', linewidth=.8)
    ax.set_yticks(y, gen_labels)
    ax.invert_yaxis()
    ax.set_xlim(.5, 1.0)
    ax.set_xlabel('Balanced accuracy')
    ax.set_title('(b) Unseen generators')
    ax.grid(True, axis='x', alpha=.2)

    ax = axes[2]
    for method, marker in [('exact', 'o'), ('randomized', 's')]:
        sub = ranks[ranks['method'].eq(method)].sort_values('rank')
        ax.plot(sub['rank'], sub['accuracy'], marker=marker, linewidth=1.3,
                markersize=3.5, label=method.capitalize())
    ax.set_xticks(rank_ticks)
    ax.set_ylim(.88, .905)
    ax.set_xlabel('Global rank k')
    ax.set_ylabel('Test accuracy')
    ax.set_title('(c) Rank sweep (window rank 32)')
    ax.grid(True, axis='y', alpha=.2)
    ax.legend(frameon=False, loc='lower right')

    fig.tight_layout(w_pad=1.0)
    fig.savefig(root / 'fig_results.pdf', bbox_inches='tight')
    fig.savefig(root / 'fig_results.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {root / 'fig_results.pdf'} and {root / 'fig_results.png'}")
    print(f"Wrote {rank_dir / 'rank_sweep.pdf'} and {rank_dir / 'rank_sweep.png'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

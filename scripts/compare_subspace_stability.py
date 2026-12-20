#!/usr/bin/env python3
"""Compare within-class and between-class stacked-SVD subspace distances.

Principal angles between human/human, AI/AI and human/AI bases built from
disjoint caption-group halves of the training clips, plus the full-train
human/AI angle. Run: python scripts/compare_subspace_stability.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import train_evaluate as evaluation
from music_svd_detection.spectral import SpectralConfig


def _summary_row(repeat: int, comparison: str, b0: np.ndarray, b1: np.ndarray) -> tuple[dict, list[dict]]:
    summary, _, angles = evaluation.compare_class_bases(b0, b1)
    row = {
        "repeat": repeat,
        "comparison": comparison,
        "mean_principal_angle_deg": summary["mean_principal_angle_deg"],
        "median_principal_angle_deg": summary["median_principal_angle_deg"],
        "mean_squared_principal_cosine": summary["mean_squared_principal_cosine"],
        "mean_matched_abs_cosine": summary["mean_matched_abs_cosine"],
        # The leading directions are well determined; the trailing ones sit in
        # a flat part of the spectrum and rotate even between two halves of
        # one class, so report the smallest angles separately.
        "mean_first5_angle_deg": float(np.mean([a["angle_deg"] for a in angles[:5]])),
        "max_principal_angle_deg": summary["max_principal_angle_deg"],
    }
    return row, [{"repeat": repeat, "comparison": comparison, **angle} for angle in angles]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_harmonized.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/default.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/subspace_stability"))
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--oversample", type=int, default=None)
    ap.add_argument("--power-iters", type=int, default=None)
    ap.add_argument("--stack-block-columns", type=int, default=65536)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunksize", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--keep-stacked-matrices", action="store_true")
    ap.add_argument("--max-clips-per-half", type=int, default=None,
                    help="optional: subsample each class half to this many clips (quick check only)")
    ap.add_argument("--skip-full", action="store_true",
                    help="do not rebuild the full-train human/AI bases")
    args = ap.parse_args()
    if min(args.repeats, args.workers, args.chunksize) < 1:
        ap.error("--repeats, --workers and --chunksize must be positive")

    cfgd = json.loads(args.config.read_text())
    cfg = evaluation._config_from_dict(cfgd)
    rank = int(args.rank or cfgd.get("class_space_rank", 16))
    oversample = int(args.oversample if args.oversample is not None else cfgd.get("class_space_oversample", 8))
    power_iters = int(args.power_iters if args.power_iters is not None else cfgd.get("class_space_power_iterations", 2))
    df = pd.read_csv(args.manifest)
    if "processing_status" in df:
        df = df[df["processing_status"].eq("ok")].copy()
    train = df[df["split"].eq("train")].copy()
    group_col = "caption_group" if "caption_group" in train else "ytid"
    train[group_col] = train[group_col].fillna(train["ytid"]).astype(str)
    # Retain only complete matched pairs and whole caption groups.
    pair_counts = train.groupby("ytid")["label"].agg(["count", "sum"])
    good_ids = pair_counts.index[(pair_counts["count"] == 2) & (pair_counts["sum"] == 1)]
    train = train[train["ytid"].isin(good_ids)].copy()
    groups = np.asarray(sorted(train[group_col].unique()))
    if len(groups) < 4:
        raise ValueError("Need at least four caption groups in training data")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "settings.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()},
         "rank": rank, "oversample": oversample, "power_iters": power_iters,
         "n_train_clips": int(len(train)), "n_caption_groups": int(len(groups))}, indent=2))
    rng = np.random.default_rng(args.seed)
    summary_rows: list[dict] = []
    angle_rows: list[dict] = []
    t_start = time.perf_counter()

    if not args.skip_full:
        full = {}
        for label, class_name in ((0, "human"), (1, "ai")):
            paths = train.loc[train["label"].astype(int).eq(label), "processed_path"].astype(str).tolist()
            basis, _ = evaluation._fit_stacked_basis(
                paths, cfg, args.output_dir / f".stability_full_{class_name}.f32", rank, oversample,
                power_iters, args.stack_block_columns, args.seed + label, args.workers,
                args.chunksize, args.keep_stacked_matrices,
            )
            full[label] = basis
            print(f"full train: {class_name}: {len(paths)} clips, basis {basis.shape}", flush=True)
        row, angle_data = _summary_row(0, "between_human_ai_full_train", full[0], full[1])
        summary_rows.append(row)
        angle_rows.extend(angle_data)
    for repeat in range(1, args.repeats + 1):
        shuffled = groups.copy()
        rng.shuffle(shuffled)
        cut = len(shuffled) // 2
        group_a, group_b = set(shuffled[:cut]), set(shuffled[cut:])
        parts = {
            "a": train[train[group_col].isin(group_a)],
            "b": train[train[group_col].isin(group_b)],
        }
        bases: dict[tuple[int, str], np.ndarray] = {}
        for part_name, subset in parts.items():
            for label, class_name in ((0, "human"), (1, "ai")):
                paths = subset.loc[subset["label"].astype(int).eq(label), "processed_path"].astype(str).tolist()
                if args.max_clips_per_half is not None and len(paths) > args.max_clips_per_half:
                    keep = rng.choice(len(paths), size=args.max_clips_per_half, replace=False)
                    paths = [paths[i] for i in sorted(keep)]
                if len(paths) <= rank:
                    raise ValueError(f"Repeat {repeat} {class_name}/{part_name} has only {len(paths)} clips")
                matrix_path = args.output_dir / f".stability_r{repeat}_{class_name}_{part_name}.f32"
                basis, _ = evaluation._fit_stacked_basis(
                    paths, cfg, matrix_path, rank, oversample, power_iters,
                    args.stack_block_columns, args.seed + 10000 * repeat + label * 10 + (part_name == "b"),
                    args.workers, args.chunksize, args.keep_stacked_matrices,
                )
                bases[(label, part_name)] = basis
                print(f"repeat {repeat}: {class_name} {part_name}: {len(paths)} clips, basis {basis.shape}")

        comparisons = [
            ("within_human", bases[(0, "a")], bases[(0, "b")]),
            ("within_ai", bases[(1, "a")], bases[(1, "b")]),
            ("between_human_ai", bases[(0, "a")], bases[(1, "a")]),
            ("between_human_ai_cross_split", bases[(0, "b")], bases[(1, "b")]),
        ]
        for name, b0, b1 in comparisons:
            row, angle_data = _summary_row(repeat, name, b0, b1)
            summary_rows.append(row)
            angle_rows.extend(angle_data)

    details = pd.DataFrame(summary_rows)
    details.to_csv(args.output_dir / "subspace_stability_repeats.csv", index=False)
    pd.DataFrame(angle_rows).to_csv(args.output_dir / "subspace_stability_angles.csv", index=False)
    aggregate = details.groupby("comparison").agg(
        repeats=("repeat", "nunique"),
        mean_angle_deg=("mean_principal_angle_deg", "mean"),
        std_angle_deg=("mean_principal_angle_deg", "std"),
        median_angle_deg=("median_principal_angle_deg", "median"),
        mean_squared_principal_cosine=("mean_squared_principal_cosine", "mean"),
        mean_matched_abs_cosine=("mean_matched_abs_cosine", "mean"),
        mean_first5_angle_deg=("mean_first5_angle_deg", "mean"),
        std_first5_angle_deg=("mean_first5_angle_deg", "std"),
        max_principal_angle_deg=("max_principal_angle_deg", "mean"),
    ).reset_index()
    aggregate.to_csv(args.output_dir / "subspace_stability_summary.csv", index=False)
    print(aggregate.to_string(index=False))
    within = details[details["comparison"].str.startswith("within")]
    between = details[details["comparison"].isin(["between_human_ai", "between_human_ai_cross_split"])]
    if not within.empty and not between.empty:
        print(f"\nMean angle, same-size halves: within-class {within['mean_principal_angle_deg'].mean():.2f} deg "
              f"(range {within['mean_principal_angle_deg'].min():.2f}-{within['mean_principal_angle_deg'].max():.2f}), "
              f"between-class {between['mean_principal_angle_deg'].mean():.2f} deg "
              f"(range {between['mean_principal_angle_deg'].min():.2f}-{between['mean_principal_angle_deg'].max():.2f})")
        print("The human/AI angle is meaningful only if the between-class range lies clearly above the within-class range.")
    print(f"Elapsed {time.perf_counter() - t_start:.0f} s")
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

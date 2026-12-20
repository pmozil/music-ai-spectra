#!/usr/bin/env python3
"""Condition numbers and singular gaps of the matrices the pipeline factors.

Per clip: L (279 x 858) and its 64-frame windows (279 x 64): cond = s_1/s_min,
and the relative gap s_r/s_{r+1} at the ranks we use (r=20 for L, r=32 for the
window bases). Stacked matrix A of the library comparison (N=200 training clips):
cond(A), cond of the Gram matrix A A^T, and the gap s_20/s_21.
Run: python scripts/conditioning_summary.py --workers 4
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import train_evaluate as evaluation
from compare_library_svd import real_blocks
from music_svd_detection.parallel import limit_worker_threads

_CFG = None
WINDOW_RANK = 32
CLIP_RANK = 20


def _init(cfg):
    global _CFG
    limit_worker_threads()
    _CFG = cfg


def _one(path: str) -> dict[str, float]:
    lm = np.asarray(evaluation.read_logmag(path, _CFG), dtype=np.float64)
    s = np.linalg.svd(lm, compute_uv=False)
    w, step = _CFG.subspace_window_frames, _CFG.subspace_step_frames
    conds, gaps = [], []
    for start in range(0, lm.shape[1] - w + 1, step):
        sw = np.linalg.svd(lm[:, start:start + w], compute_uv=False)
        conds.append(sw[0] / sw[-1])
        gaps.append(sw[WINDOW_RANK - 1] / sw[WINDOW_RANK])
    return {"cond_L": float(s[0] / s[-1]), "gap_L_20": float(s[CLIP_RANK - 1] / s[CLIP_RANK]),
            "median_cond_window": float(np.median(conds)), "max_cond_window": float(np.max(conds)),
            "median_gap_window_32": float(np.median(gaps)), "min_gap_window_32": float(np.min(gaps))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_harmonized.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/default.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/conditioning"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stack-clips", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261125, help="same clips as compare_library_svd.py")
    args = ap.parse_args()

    cfg = evaluation._config_from_dict(json.loads(args.config.read_text()))
    df = pd.read_csv(args.manifest)
    if "processing_status" in df:
        df = df[df["processing_status"].eq("ok")].copy()
    df = df.reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(cfg,)) as pool:
        rows = list(pool.map(_one, df["processed_path"].astype(str), chunksize=8))
    data = pd.concat([df[["sample_id", "ytid", "label", "generator", "split"]], pd.DataFrame(rows)], axis=1)
    data.to_csv(args.output_dir / "per_clip_conditioning.csv", index=False)
    data["group"] = np.where(data["label"].eq(0), "human", data["generator"])
    cols = [c for c in rows[0]]
    summary = data.groupby("group")[cols].median()
    summary.loc["all clips"] = data[cols].median()
    summary.to_csv(args.output_dir / "per_clip_summary.csv")

    a = np.hstack(real_blocks(args.manifest, args.config, args.stack_clips, "train", args.seed))
    s = np.linalg.svd(a, compute_uv=False)
    stacked = {"n_clips": args.stack_clips, "rows": int(a.shape[0]), "cols": int(a.shape[1]),
               "sigma_1": float(s[0]), "sigma_20": float(s[19]), "sigma_21": float(s[20]),
               "sigma_min": float(s[-1]), "cond_A": float(s[0] / s[-1]),
               "cond_gram_AAt": float((s[0] / s[-1]) ** 2), "gap_20": float(s[19] / s[20])}
    (args.output_dir / "stacked_conditioning.json").write_text(json.dumps(stacked, indent=2))
    pd.DataFrame({"index": np.arange(1, s.size + 1), "sigma": s}).to_csv(
        args.output_dir / "stacked_singular_values.csv", index=False)

    pd.set_option("display.width", 200)
    print("Per-clip medians:")
    print(summary.round(3).to_string())
    print("\nStacked matrix:", json.dumps(stacked, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

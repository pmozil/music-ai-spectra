#!/usr/bin/env python3
"""Per-clip energy ranks (r90, r95) and effective rank from the exact SVD.

r_p is the smallest k with sigma_1^2 + ... + sigma_k^2 >= p * ||L||_F^2 for the
cropped log-magnitude spectrogram L. Reports medians per class and generator,
and for caption-matched pairs the median of (AI - human) with a bootstrap CI.
Run: python scripts/rank_energy_summary.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import train_evaluate as evaluation
from music_svd_detection.parallel import limit_worker_threads
from music_svd_detection.spectral import SpectralConfig, effective_rank

LEVELS = (0.80, 0.90, 0.95)


def energy_ranks(s: np.ndarray) -> dict[str, float]:
    """r80/r90/r95, effective rank and top-20 energy from singular values s."""
    s = np.asarray(s, dtype=np.float64)
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    out = {f"r{int(p * 100)}": int(np.searchsorted(energy, p - 1e-12) + 1) for p in LEVELS}
    out["effective_rank"] = float(effective_rank(s))
    out["top20_energy"] = float(energy[min(19, s.size - 1)])
    out["n_singular_values"] = int(s.size)
    return out


_CFG: SpectralConfig | None = None


def _init(cfg: SpectralConfig) -> None:
    global _CFG
    limit_worker_threads()
    _CFG = cfg


def _one(path: str) -> dict[str, float]:
    lm = evaluation.read_logmag(path, _CFG)
    return energy_ranks(np.linalg.svd(np.asarray(lm, dtype=np.float64), compute_uv=False))


def paired_differences(df: pd.DataFrame, cols: list[str], reps: int, seed: int) -> pd.DataFrame:
    """Median of (AI - human) over caption-matched pairs, caption-group bootstrap CI."""
    wide = df.pivot_table(index="ytid", columns="label", values=cols, aggfunc="first").dropna()
    groups = df.drop_duplicates("ytid").set_index("ytid").loc[wide.index, "caption_group"].astype(str).to_numpy()
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    rows = []
    for c in cols:
        d = (wide[(c, 1)] - wide[(c, 0)]).to_numpy(dtype=float)
        boot = np.empty(reps)
        for b in range(reps):
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            boot[b] = np.median(d[idx])
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"measure": c, "n_pairs": int(d.size), "median_ai_minus_human": float(np.median(d)),
                     "ci95_low": float(lo), "ci95_high": float(hi),
                     "fraction_pairs_ai_lower": float(np.mean(d < 0)),
                     "fraction_pairs_equal": float(np.mean(d == 0))})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_harmonized.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/default.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/rank_energy"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunksize", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    cfg = evaluation._config_from_dict(json.loads(args.config.read_text()))
    df = pd.read_csv(args.manifest)
    if "processing_status" in df:
        df = df[df["processing_status"].eq("ok")].copy()
    df = df.reset_index(drop=True)
    df["caption_group"] = (df["caption_group"] if "caption_group" in df else df["ytid"]).fillna(df["ytid"]).astype(str)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    paths = df["processed_path"].astype(str).tolist()
    if args.workers == 1:
        _init(cfg)
        feats = [_one(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(cfg,)) as pool:
            feats = list(pool.map(_one, paths, chunksize=args.chunksize))
    data = pd.concat([df, pd.DataFrame(feats)], axis=1)
    keep = [c for c in ("sample_id", "ytid", "caption_group", "label", "generator", "split") if c in data]
    measures = [f"r{int(p * 100)}" for p in LEVELS] + ["effective_rank", "top20_energy"]
    data[keep + measures + ["n_singular_values"]].to_csv(args.output_dir / "per_clip_ranks.csv", index=False)
    print(f"SVD of {len(data)} clips in {time.perf_counter() - t0:.0f} s", flush=True)

    data["group"] = np.where(data["label"].astype(int).eq(0), "human", data["generator"].astype(str))
    by_class = data.assign(cls=np.where(data["label"].astype(int).eq(0), "human", "ai")).groupby("cls")[measures]
    summary = pd.concat({"median": by_class.median(), "q25": by_class.quantile(0.25),
                         "q75": by_class.quantile(0.75)}, axis=1)
    summary.to_csv(args.output_dir / "summary_by_class.csv")
    by_gen = data.groupby("group")[measures].median()
    by_gen.insert(0, "n_clips", data.groupby("group").size())
    by_gen.to_csv(args.output_dir / "summary_by_generator.csv")
    diffs = paired_differences(data, measures, args.bootstrap, args.seed)
    diffs.to_csv(args.output_dir / "paired_differences.csv", index=False)
    (args.output_dir / "settings.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "n_clips": int(len(data))}, indent=2))

    pd.set_option("display.width", 200)
    print("\nMedian (IQR) by class:")
    print(summary.round(3).to_string())
    print("\nMedian by generator:")
    print(by_gen.round(3).to_string())
    print("\nCaption-matched pairs, AI minus human:")
    print(diffs.round(3).to_string(index=False))
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

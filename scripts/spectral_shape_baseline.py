#!/usr/bin/env python3
"""Spectral-shape baselines inside the 0-6 kHz crop.

Logistic regression on the long-term average spectrum (24 bands) and simple
shape statistics of the same log-magnitude spectrogram the SVD features use.
Run: python scripts/spectral_shape_baseline.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import train_evaluate as evaluation
from music_svd_detection.parallel import limit_worker_threads
from music_svd_detection.spectral import SpectralConfig


def bin_frequencies(cfg: SpectralConfig) -> np.ndarray:
    """Centre frequencies of the rows of L (same rule as log_magnitude_spectrogram)."""
    freqs = np.fft.rfftfreq(cfg.n_fft, d=1.0 / cfg.sample_rate)
    if cfg.max_freq_hz and cfg.max_freq_hz > 0:
        freqs = freqs[freqs <= cfg.max_freq_hz]
    return freqs


def shape_features(logmag: np.ndarray, freqs: np.ndarray, n_bands: int) -> dict[str, float]:
    """Spectral statistics of one clip's cropped log-magnitude spectrogram."""
    lm = np.asarray(logmag, dtype=np.float64)
    if lm.shape[0] != freqs.size:
        raise ValueError(f"Spectrogram has {lm.shape[0]} rows, expected {freqs.size}")
    ltas = lm.mean(axis=1)                       # long-term average log spectrum
    feats: dict[str, float] = {}
    for b, idx in enumerate(np.array_split(np.arange(freqs.size), n_bands)):
        feats[f"ltas_band_{b:02d}"] = float(ltas[idx].mean())

    # Linear power from the log magnitude (the per-clip mean shift cancels in ratios).
    power = np.exp(2.0 * (lm - lm.max()))
    p = power.mean(axis=1)
    total = float(p.sum())
    cum = np.cumsum(p) / total
    top = float(freqs[-1])
    feats.update({
        "spectral_centroid_hz": float(np.sum(freqs * p) / total),
        "rolloff85_hz": float(freqs[np.searchsorted(cum, 0.85)]),
        "rolloff95_hz": float(freqs[np.searchsorted(cum, 0.95)]),
        "ltas_slope_per_khz": float(np.polyfit(freqs / 1000.0, ltas, 1)[0]),
        "energy_frac_4k_top": float(p[freqs >= 4000.0].sum() / total),
        "energy_frac_5k_top": float(p[freqs >= min(5000.0, top)].sum() / total),
        "spectral_flatness": float(np.exp(np.mean(np.log(p + 1e-300))) / np.mean(p)),
        "temporal_std": float(lm.std(axis=1).mean()),
    })
    return feats


_CTX: tuple[SpectralConfig, np.ndarray, int] | None = None


def _init(cfg: SpectralConfig, freqs: np.ndarray, n_bands: int) -> None:
    global _CTX
    limit_worker_threads()
    _CTX = (cfg, freqs, n_bands)


def _one(path: str) -> dict[str, float]:
    cfg, freqs, n_bands = _CTX
    return shape_features(evaluation.read_logmag(path, cfg), freqs, n_bands)


def per_generator(df: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Each generator's AI test clips with their caption-matched human clips."""
    rows = []
    for (model, gen), g in preds[preds["label"].eq(1)].groupby(["model", "generator"]):
        ids = set(g["ytid"])
        sub = preds[preds["model"].eq(model) & preds["ytid"].isin(ids)]
        y = sub["label"].astype(int).to_numpy()
        if np.unique(y).size < 2:
            continue
        rows.append({
            "model": model, "generator": gen, "n_test_pairs": int(len(ids)),
            "balanced_accuracy": float(balanced_accuracy_score(y, sub["prediction"])),
            "roc_auc": float(roc_auc_score(y, sub["probability_ai"])),
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_harmonized.csv"))
    ap.add_argument("--config", type=Path, default=Path("configs/default.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/spectral_shape_baseline"))
    ap.add_argument("--bands", type=int, default=24, help="equal-width bands for the long-term spectrum")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunksize", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    cfgd = json.loads(args.config.read_text())
    cfg = evaluation._config_from_dict(cfgd)
    freqs = bin_frequencies(cfg)
    df = pd.read_csv(args.manifest)
    if "processing_status" in df:
        df = df[df["processing_status"].eq("ok")].copy()
    df = df.reset_index(drop=True)
    if "caption_group" in df:
        df["caption_group"] = df["caption_group"].fillna(df["ytid"]).astype(str)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    paths = df["processed_path"].astype(str).tolist()
    if args.workers == 1:
        _init(cfg, freqs, args.bands)
        feats = [_one(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(cfg, freqs, args.bands)) as pool:
            feats = list(pool.map(_one, paths, chunksize=args.chunksize))
    fdf = pd.DataFrame(feats)
    data = pd.concat([df, fdf], axis=1)
    keep = [c for c in ("sample_id", "ytid", "caption_group", "label", "generator", "split") if c in data]
    data[keep + list(fdf.columns)].to_csv(args.output_dir / "spectral_shape_features.csv", index=False)
    print(f"Features for {len(data)} clips ({freqs.size} bins up to {freqs[-1]:.0f} Hz) "
          f"in {time.perf_counter() - t0:.0f} s", flush=True)

    band_cols = [c for c in fdf.columns if c.startswith("ltas_band_")]
    shape_cols = [c for c in fdf.columns if not c.startswith("ltas_band_")]
    sets = [
        ("spectral_shape_scalars", shape_cols),
        ("ltas_bands", band_cols),
        ("ltas_plus_shape", band_cols + shape_cols),
    ] + [(f"single_{c}", [c]) for c in ("rolloff95_hz", "energy_frac_4k_top", "ltas_slope_per_khz")]

    rows, preds = [], []
    for name, cols in sets:
        rows.append(evaluation.metrics_row(data, cols, name, args.seed, "logistic", preds, args.bootstrap))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    pred_df = pd.concat(preds, ignore_index=True)
    pred_df.to_csv(args.output_dir / "test_predictions.csv", index=False)
    if "generator" in pred_df:
        per_generator(data, pred_df).to_csv(args.output_dir / "per_generator_metrics.csv", index=False)

    tr = data[data["split"].eq("train")]
    ltas = tr.groupby("label")[band_cols].mean().T
    ltas.columns = [("human" if int(c) == 0 else "ai") for c in ltas.columns]
    edges = np.array_split(freqs, args.bands)
    ltas.insert(0, "band_low_hz", [e[0] for e in edges])
    ltas.insert(1, "band_high_hz", [e[-1] for e in edges])
    ltas.to_csv(args.output_dir / "mean_ltas_by_class.csv", index_label="band")
    (args.output_dir / "settings.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "n_bins": int(freqs.size),
         "max_freq_hz": float(freqs[-1]), "n_clips": int(len(data))}, indent=2))

    show = ["model", "n_features", "balanced_accuracy", "balanced_accuracy_ci95_low",
            "balanced_accuracy_ci95_high", "roc_auc", "paired_ranking_accuracy"]
    print(metrics[show].round(3).to_string(index=False))
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

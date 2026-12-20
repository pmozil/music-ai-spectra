"""Share of digitally silent frames per clip, next to its r90.

Run after rank_energy_summary.py: python scripts/silence_check.py
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

CFG = json.load(open("configs/default.json"))


def measure(path):
    x, sr = sf.read(path, dtype="float64", always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n, hop = CFG["n_fft"], CFG["hop_length"]
    f, _, z = stft(x, fs=sr, window="hann", nperseg=n, noverlap=n - hop, nfft=n,
                   boundary=None, padded=False)
    mag = np.abs(z[f <= CFG.get("max_freq_hz", 1e9)])
    floor = mag <= CFG["log_epsilon"] * 10          # cells at the log floor (exact digital silence)
    frame_rms = np.sqrt(np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    return {"floor_cell_frac": float(floor.mean()),
            "silent_frame_frac": float(np.mean(frame_rms < 1e-4)),   # below -80 dBFS
            "duration_s": len(x) / sr}


if __name__ == "__main__":
    ranks = pd.read_csv("results/2026-12-19/rank_energy/per_clip_ranks.csv")
    man = pd.read_csv("data/processed/manifest_harmonized.csv")[["sample_id", "processed_path"]]
    df = ranks.merge(man, on="sample_id")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(measure, df["processed_path"], chunksize=16))
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["group"] = np.where(df["label"].eq(0), "human", df["generator"])
    df["has_silence"] = df["silent_frame_frac"] > 0.05
    out = df.groupby("group").agg(
        clips=("r90", "size"),
        median_r90=("r90", "median"),
        pct_clips_over_5pct_silent=("has_silence", "mean"),
        median_silent_frame_frac=("silent_frame_frac", "median"),
        median_floor_cell_frac=("floor_cell_frac", "median"),
        median_duration_s=("duration_s", "median"),
    )
    out["median_r90_clips_without_silence"] = df[~df["has_silence"]].groupby("group")["r90"].median()
    df.drop(columns="processed_path").to_csv("results/2026-12-19/rank_energy/silence_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())
    print("\nSpearman correlation r90 vs silent-frame fraction:",
          round(df["r90"].corr(df["silent_frame_frac"], method="spearman"), 3))

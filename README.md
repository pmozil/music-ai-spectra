# AI-generated music detection with SVD and subspace comparison

Caption-matched human (MusicCaps) and AI (FakeMusicCaps) clips are turned into log-magnitude spectrograms (279 x 858, 0-6 kHz). Each clip gets an exact SVD (singular values, singular-vector descriptors, principal angles between time windows). Stacked training matrices `A = [L_1 ... L_N]` are factored with our own streaming randomized SVD. One joint SVD is taken per human/AI pair.

## Setup

Requirements: Python 3.10+, FFmpeg (`ffmpeg` and `ffprobe` on `PATH`), and disk space for the audio.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest
```

## Data

Audio is not stored in the repository (`data/raw/` and `data/processed/` are ignored). `data/manifest.csv` lists the 3,693 caption-matched pairs. To download and preprocess them:

```bash
python scripts/download_manifest_audio.py --workers 2
python scripts/preprocess_audio.py --manifest data/processed/manifest_downloaded.csv
```

This writes `data/processed/manifest_harmonized.csv` and the processed WAVs (mono, 22.05 kHz, 7 kHz low-pass, MP3 96 kbit/s, -23 LUFS). Some YouTube originals are no longer available, so the number of pairs can differ slightly.

## Pipeline

```bash
python scripts/extract_features.py
python scripts/pairwise_svd.py
python scripts/train_evaluate.py --pairwise-features data/processed/pairwise_svd_features.csv
python scripts/leave_one_generator_out.py
```

- `extract_features.py`: exact per-clip SVD features (singular values, sign-invariant singular-vector descriptors, windowed principal angles).
- `pairwise_svd.py`: one SVD of `[L_human L_AI]` per pair.
- `train_evaluate.py`: human-only and AI-only stacked bases with our randomized SVD, logistic regression / KNN / GMM, caption-group bootstrap CIs. Writes `artifacts/metrics.csv`.
- `leave_one_generator_out.py`: each generator and its paired human clips held out of training.

Settings are in `configs/default.json`. All scripts use fixed seeds.

## Own code and library code

- Our randomized SVD: `src/music_svd_detection/shared_basis.py` (`randomized_shared_svd_basis`, streaming over clips; `randomized_svd_matrix` for in-memory matrices).
- Per-clip features and principal angles: `src/music_svd_detection/spectral.py`.
- Library calls: exact SVD `numpy.linalg.svd` (LAPACK), STFT `scipy.signal.stft`, classifiers and the comparison randomized SVD from scikit-learn, audio processing with FFmpeg.

## Reproducing the final report

Run from the repository root after the data and pipeline steps. Each result folder also contains a `settings.json` or the config used.

| Report item | Script | Command | Results |
|---|---|---|---|
| Figure 1 (randomized vs exact SVD: accuracy and runtime) | `compare_library_svd.py` | `python scripts/compare_library_svd.py --output-dir results/2026-12-19/library_svd` | `results/2026-12-19/library_svd/`, figure `fig_rsvd_vs_exact.pdf` |
| Figure 2 (feature groups, unseen generators, rank sweep) | `train_evaluate.py`, `leave_one_generator_out.py`, `rank_sweep.py`, then `build_report_figures.py` | `python scripts/rank_sweep.py --ranks 8,16,32,40,64 --window-rank 32 --output-dir results/2026-11-30/rank_sweep`; `python scripts/build_report_figures.py --results-dir results/2026-11-30` | `results/2026-11-30/` (`ablation/feature_ablation.csv` = `artifacts/metrics.csv`), figure `fig_results.pdf` |
| Figure 3a (principal angles between class bases) | `compare_subspace_stability.py` | `python scripts/compare_subspace_stability.py --workers 4 --repeats 5 --output-dir results/2026-12-19/subspace_stability` | `results/2026-12-19/subspace_stability/` |
| Figure 3b (r90 with and without silent clips) | `rank_energy_summary.py`, `silence_check.py` | `python scripts/rank_energy_summary.py --workers 4 --output-dir results/2026-12-19/rank_energy`; `python scripts/silence_check.py` | `results/2026-12-19/rank_energy/` |
| Figure 3 (plot) | `build_final_figures.py` | `python scripts/build_final_figures.py` | `fig_final_checks.pdf` |
| Table 1 (condition numbers) | `conditioning_summary.py` | `python scripts/conditioning_summary.py --workers 4 --output-dir results/2026-12-19/conditioning` | `results/2026-12-19/conditioning/` |
| Table 2, bandwidth rows | `check_processed_bandwidth.py`, `generator_report.py` | `python scripts/check_processed_bandwidth.py`; see the next row | `results/2026-12-19/table1_ci/` |
| Table 2, rank-20 and first-pipeline rows with CIs | `compare_exact_randomized.py`, `generator_report.py` | `python scripts/compare_exact_randomized.py --rank 20 --output-dir artifacts/svd_rank20`; `python scripts/generator_report.py --compare-dir artifacts/svd_rank20 --train-eval-dir artifacts --output-dir results/2026-12-19/table1_ci` | `results/2026-12-19/table1_ci/` |
| Table 2, tonal-balance row (average spectrum) | `spectral_shape_baseline.py` | `python scripts/spectral_shape_baseline.py --workers 4 --output-dir results/2026-12-19/spectral_shape` | `results/2026-12-19/spectral_shape/` |
| Table 2, feature-group rows | `train_evaluate.py` | see Pipeline | `results/2026-11-30/ablation/` |

Notes:

- `results/2026-11-30/` was produced on a second copy of the data (5,168 training clips instead of 5,170).
- An earlier timing run in `results/2026-11-30/library_svd/` was made on a busy machine; the report uses `results/2026-12-19/library_svd/`.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_library_svd  # noqa: E402
import spectral_shape_baseline as shape  # noqa: E402
from music_svd_detection.spectral import SpectralConfig, log_magnitude_spectrogram  # noqa: E402


def test_bin_frequencies_match_cropped_spectrogram_rows():
    cfg = SpectralConfig(sample_rate=22050, n_fft=1024, hop_length=256, max_freq_hz=6000)
    x = np.random.default_rng(0).standard_normal(22050).astype(np.float32)
    lm = log_magnitude_spectrogram(x, 22050, cfg)
    freqs = shape.bin_frequencies(cfg)
    assert freqs.size == lm.shape[0] == 279
    feats = shape.shape_features(lm, freqs, n_bands=24)
    assert sum(k.startswith("ltas_band_") for k in feats) == 24
    assert 0 < feats["spectral_centroid_hz"] < 6000
    assert feats["rolloff85_hz"] <= feats["rolloff95_hz"]
    assert 0 < feats["energy_frac_5k_top"] <= feats["energy_frac_4k_top"] < 1


def test_shape_features_see_a_darker_spectrum():
    cfg = SpectralConfig(sample_rate=22050, n_fft=1024, hop_length=256, max_freq_hz=6000)
    freqs = shape.bin_frequencies(cfg)
    x = np.random.default_rng(1).standard_normal(22050)
    dark = np.convolve(x, np.ones(8) / 8, "same")
    f_white = shape.shape_features(log_magnitude_spectrogram(x, 22050, cfg), freqs, 8)
    f_dark = shape.shape_features(log_magnitude_spectrogram(dark, 22050, cfg), freqs, 8)
    assert f_dark["spectral_centroid_hz"] < f_white["spectral_centroid_hz"]
    assert f_dark["ltas_slope_per_khz"] < f_white["ltas_slope_per_khz"]


def test_speedup_table_divides_exact_by_rsvd_time():
    sm = pd.DataFrame([
        {"n_clips": 10, "cols_T": 100, "method": "exact_numpy_lapack", "power_iters_q": np.nan,
         "seconds": 2.0, "seconds_min": 1.8, "predicted_flops": 100.0},
        {"n_clips": 10, "cols_T": 100, "method": "own_randomized", "power_iters_q": 1,
         "seconds": 0.5, "seconds_min": 0.45, "predicted_flops": 20.0},
    ])
    sp = compare_library_svd.speedup_table(sm)
    assert len(sp) == 1
    row = sp.iloc[0]
    assert np.isclose(row.speedup_measured, 4.0)
    assert np.isclose(row.speedup_measured_min_times, 4.0)
    assert np.isclose(row.speedup_predicted_flops, 5.0)


def test_energy_ranks_count_squared_singular_values():
    import rank_energy_summary as ranks

    s = np.array([3.0, 2.0, 1.0, 1.0, 1.0])  # energies 9, 4, 1, 1, 1 of 16
    out = ranks.energy_ranks(s)
    assert out["r80"] == 2   # 13/16 = 0.81
    assert out["r90"] == 4   # 15/16 = 0.94 (14/16 = 0.875 is not enough)
    assert out["r95"] == 5
    assert np.isclose(out["top20_energy"], 1.0)

"""
Unit tests kiểm thử toàn bộ thuật toán Hurst, DFA, MFDFA và Surrogates.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
from run_stage3 import median_surrogate_mfdfa
from src.fractal import (
    generate_fgn,
    shuffle_series,
    phase_randomized_surrogate,
    rs_hurst,
    dfa_hurst,
    mfdfa
)


def test_rs_hurst_white_noise():
    np.random.seed(42)
    white_noise = np.random.normal(0, 1, 2000)
    h_rs, _ = rs_hurst(white_noise, anis_lloyd_correct=True)
    assert pytest.approx(h_rs, abs=0.1) == 0.5


def test_dfa_hurst_fgn():
    # Sinh fGn H=0.7
    fgn_07 = generate_fgn(n_samples=2000, H=0.7, seed=42)
    h_dfa, _ = dfa_hurst(fgn_07, order=1)
    assert pytest.approx(h_dfa, abs=0.08) == 0.7


def test_surrogates_properties():
    series = np.random.normal(0, 1, 500)
    
    # 1. Shuffle phải giữ nguyên Mean và Std
    shuf = shuffle_series(series, seed=42)
    assert pytest.approx(np.mean(shuf), abs=1e-5) == np.mean(series)
    assert pytest.approx(np.std(shuf), abs=1e-5) == np.std(series)

    # 2. Phase surrogate phải giữ nguyên năng lượng phổ (Energy / Variance)
    surr = phase_randomized_surrogate(series, seed=42)
    assert pytest.approx(np.var(surr), abs=1e-3) == np.var(series)


def test_median_surrogate_returns_the_middle_run():
    """Kết quả là một lần chạy thật có Δα đứng giữa, và lặp lại được."""
    series = np.random.default_rng(0).standard_t(4, 400)
    result, widths = median_surrogate_mfdfa(series, shuffle_series, n_runs=6)
    assert len(set(widths)) == 6
    assert result["delta_alpha"] == np.sort(widths)[2]
    assert mfdfa(shuffle_series(series, seed=result["seed"]))["delta_alpha"] == result["delta_alpha"]
    assert np.array_equal(widths, median_surrogate_mfdfa(series, shuffle_series, n_runs=6)[1])


def test_mfdfa_output_shape():
    series = np.random.normal(0, 1, 1000)
    q_arr = np.linspace(-3, 3, 21)
    res = mfdfa(series, q_list=q_arr)

    assert len(res["h_q"]) == 21
    assert len(res["tau_q"]) == 21
    assert len(res["alpha"]) == 21
    assert res["delta_alpha"] >= 0.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
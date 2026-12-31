"""
Unit tests kiểm thử logic Chow test, Sup-F test, CUSUM test, PELT, và Consensus.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
import numpy as np
from src.breaks import (
    chow_test,
    chow_test_volatility,
    quandt_andrews_sup_f,
    cusum_ols_breaks,
    detect_pelt_breaks,
    consensus_breaks,
    evaluate_break_metrics,
    evaluate_break_metrics_from_dates
)


def test_chow_test_synthetic():
    np.random.seed(42)
    # Tạo chuỗi có điểm nhảy mean ở idx = 100
    s1 = np.random.normal(0, 1, 100)
    s2 = np.random.normal(5, 1, 100)  # Nhảy mean +5
    series = pd.Series(np.concatenate([s1, s2]))

    res = chow_test(series, break_idx=100)
    assert res["is_break"] is True
    assert res["p_value"] < 0.001


@pytest.mark.parametrize("break_idx", [0, 4, 196, 200])
def test_chow_test_rejects_breaks_too_close_to_edges(break_idx):
    series = pd.Series(np.arange(200, dtype=float))

    result = chow_test(series, break_idx)

    assert result["f_stat"] == 0.0
    assert result["p_value"] == 1.0
    assert result["is_break"] is False


def test_chow_test_accepts_slice_and_returns_break_date():
    rng = np.random.default_rng(42)
    index = pd.date_range("2024-01-01", periods=100, freq="D")
    series = pd.Series(
        np.concatenate([
            rng.normal(0, 1, 50),
            rng.normal(5, 1, 50)
        ]),
        index=index
    )

    result = chow_test(series, slice(50, 60))

    assert result["break_index"] == 50
    assert result["break_date"] == index[50]
    assert result["is_break"] is True


def test_chow_test_volatility_detects_variance_change():
    rng = np.random.default_rng(42)
    series = pd.Series(np.concatenate([
        rng.normal(0, 0.1, 100),
        rng.normal(0, 2.0, 100)
    ]))

    result = chow_test_volatility(series, break_idx=100)

    assert result["is_break"] is True
    assert result["p_value"] < 0.05


def test_quandt_andrews_sup_f():
    np.random.seed(42)
    s1 = np.random.normal(0, 1, 100)
    s2 = np.random.normal(3, 1, 100)
    series = pd.Series(np.concatenate([s1, s2]))

    res = quandt_andrews_sup_f(series, trimming=0.15)
    assert abs(res["best_index"] - 100) <= 10
    assert res["sup_f"] > 10.0


def test_quandt_andrews_sup_f_returns_empty_result_for_short_range():
    result = quandt_andrews_sup_f(pd.Series(np.arange(10.0)), trimming=0.5)

    assert result == {
        "sup_f": 0.0,
        "p_value": 1.0,
        "best_index": -1,
        "best_date": None
    }


@pytest.mark.parametrize("test_volatility", [True, False])
def test_cusum_ols_breaks_returns_statistics(test_volatility):
    rng = np.random.default_rng(42)
    series = pd.Series(rng.normal(size=100))

    result = cusum_ols_breaks(series, test_volatility=test_volatility)

    assert set(result) == {"stat", "p_value", "is_break"}
    assert np.isfinite(result["stat"])
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["is_break"] == (result["p_value"] < 0.05)


def test_cusum_ols_breaks_returns_non_break_for_short_series():
    result = cusum_ols_breaks(pd.Series(np.arange(19.0)))

    assert result == {"stat": 0.0, "p_value": 1.0, "is_break": False}


def test_detect_pelt_breaks():
    np.random.seed(42)
    s1 = np.random.normal(0, 1, 100)
    s2 = np.random.normal(4, 1, 100)
    series = pd.Series(np.concatenate([s1, s2]))

    pelt_res = detect_pelt_breaks(series, model="l2", min_size=20)
    assert len(pelt_res["bkps"]) >= 1
    assert abs(pelt_res["bkps"][0] - 100) <= 10


def test_detect_pelt_breaks_returns_dates_and_penalty():
    rng = np.random.default_rng(42)
    index = pd.date_range("2024-01-01", periods=100, freq="D")
    series = pd.Series(
        np.concatenate([rng.normal(0, 1, 50), rng.normal(5, 1, 50)]),
        index=index
    )

    result = detect_pelt_breaks(
        series, model="l2", min_size=10, pen_multiplier=0.5
    )

    assert result["dates"] == [index[b] for b in result["bkps"]]
    assert result["penalty_used"] == pytest.approx(0.5 * np.log(len(series)))


def test_detect_pelt_breaks_returns_empty_result_for_short_series():
    result = detect_pelt_breaks(pd.Series(np.arange(39.0)), min_size=20)

    assert result == {"bkps": [], "dates": [], "penalty_used": 0.0}


def test_consensus_breaks():
    dates1 = [pd.Timestamp("2024-01-10"), pd.Timestamp("2024-05-15")]
    dates2 = [pd.Timestamp("2024-01-12"), pd.Timestamp("2024-09-01")]
    dates3 = [pd.Timestamp("2024-01-11")]

    # Mốc 2024-01-10 xuất hiện 3 lần (đạt đồng thuận >= 2)
    consensus = consensus_breaks(
        {"source_1": dates1, "source_2": dates2, "source_3": dates3},
        margin_days=5,
        min_votes=2
    )
    assert len(consensus) == 1
    assert consensus[0] == pd.Timestamp("2024-01-11")


def test_consensus_breaks_returns_empty_when_no_source_agrees():
    detected = {
        "source_1": [pd.Timestamp("2024-01-01")],
        "source_2": [pd.Timestamp("2024-03-01")]
    }

    assert consensus_breaks(detected, margin_days=5, min_votes=2) == []


def test_evaluate_break_metrics_returns_perfect_match():
    result = evaluate_break_metrics(
        true_bkps=[20, 50, 100],
        pred_bkps=[22, 48, 100],
        margin=5
    )

    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1_score"] == pytest.approx(1.0)
    assert result["num_true"] == 2
    assert result["num_pred"] == 2


@pytest.mark.parametrize(
    ("true_bkps", "pred_bkps"),
    [([], [10]), ([10], [])]
)
def test_evaluate_break_metrics_returns_zero_when_one_side_is_empty(
    true_bkps, pred_bkps
):
    result = evaluate_break_metrics(true_bkps, pred_bkps)

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0
    assert np.isnan(result["hausdorff_distance"])


def test_evaluate_break_metrics_from_dates_maps_dates_to_breakpoints():
    index = pd.date_range("2024-01-01", periods=100, freq="D")

    result = evaluate_break_metrics_from_dates(
        full_index=index,
        true_dates=[index[20], index[60]],
        pred_dates=[index[22], index[58]],
        margin=5
    )

    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1_score"] == pytest.approx(1.0)
    assert result["num_true"] == 2
    assert result["num_pred"] == 2


def test_evaluate_break_metrics_from_dates_handles_timezone_mismatch():
    index = pd.date_range(
        "2024-01-01", periods=100, freq="D", tz="America/New_York"
    )

    result = evaluate_break_metrics_from_dates(
        full_index=index,
        true_dates=[pd.Timestamp("2024-01-21")],
        pred_dates=[pd.Timestamp("2024-01-22", tz="UTC")],
        margin=2
    )

    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)


def test_evaluate_break_metrics_from_dates_returns_zero_for_empty_inputs():
    result = evaluate_break_metrics_from_dates(
        full_index=pd.DatetimeIndex([]),
        true_dates=[pd.Timestamp("2024-01-01")],
        pred_dates=[pd.Timestamp("2024-01-01")]
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0
    assert result["num_true"] == 1
    assert result["num_pred"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
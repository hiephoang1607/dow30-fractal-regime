"""
Test hồi quy cho các lỗi đã sửa trong đợt rà soát 12/2026.
Mỗi test ứng với một lỗi từng làm sai kết quả của pipeline.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

import run_stage1
import run_stage5
from src.bars import (
    construct_bars_by_symbol, construct_time_bars, intraday_bar_returns, prepare_adjusted_intraday
)
from src.breaks import chow_test_volatility, cusum_ols_breaks, detect_pelt_breaks, quandt_andrews_sup_f
from src.cleaners import check_intraday_volume, filter_price_spikes, filter_trading_hours
from src.config import SETTINGS
from src.corp_actions import apply_adj_factor_to_intraday, calculate_daily_adj_factor
from src.eda import last_n_sessions
from src.fractal import (
    binomial_cascade_hq, compute_rolling_hurst, generate_binomial_cascade, generate_fgn, hurst_null_band, mfdfa, rs_hurst
)
from src.io import get_symbol_daily, read_parquet_optimized, save_parquet_partitioned
from src.mock_data import generate_mock_data
from src.provenance import read_data_source
from src.regimes import (
    GaussianHMMRegimeDetector, block_bootstrap_ci, compute_detection_latency,
    lunde_timmermann_labels, majority_label, monthly_rule_regimes, select_hmm_config,
    trend_features, walk_forward_predictions, seed_filtered_probabilities, PROB_COLUMNS,
    evaluate_regime_predictions
)
from src.volatility import calculate_realized_volatility_5m, rolling_realized_benchmark


@pytest.fixture(scope="module")
def mock_raw():
    return generate_mock_data(start="2024-01-01", end="2024-12-31", intraday_sessions=35)


@pytest.fixture
def project_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(type(SETTINGS), "RAW_DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", tmp_path / "processed")
    monkeypatch.setattr(type(SETTINGS), "FIGURES_DIR", tmp_path / "figures")
    (tmp_path / "raw").mkdir()
    return tmp_path


# Đọc/ghi dữ liệu 

def test_saving_twice_replaces_instead_of_appending(tmp_path):
    df = pd.DataFrame({"symbol": ["A", "A", "B"], "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]), "close": [1.0, 2.0, 3.0]})
    path = tmp_path / "daily.parquet"
    save_parquet_partitioned(df, path, partition_cols=["symbol"])
    save_parquet_partitioned(df[df["symbol"] == "A"], path, partition_cols=["symbol"])

    out = read_parquet_optimized(path)
    assert len(out) == 2
    assert set(out["symbol"]) == {"A"}
    assert out["date"].dt.tz is None


def test_get_symbol_daily_uses_adjusted_prices_and_rejects_conflicts():
    df = pd.DataFrame({
        "symbol": "NVDA", "date": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
        "open": [10.0, 20.0, 20.0], "high": [11.0, 22.0, 22.0], "low": [9.0, 18.0, 18.0],
        "close": [10.0, 20.0, 20.0], "adj_close": [10.0, 10.0, 10.0]
    })
    out = get_symbol_daily(df, "NVDA")
    assert out["close"].tolist() == [10.0, 10.0]
    assert out["high"].tolist() == [11.0, 11.0]
    assert out["raw_close"].tolist() == [20.0, 10.0]

    df.loc[2, "close"] = 21.0
    with pytest.raises(ValueError, match="cùng một ngày"):
        get_symbol_daily(df, "NVDA")


def test_stage1_stops_without_raw_data(project_dirs):
    with pytest.raises(FileNotFoundError, match="--mock"):
        run_stage1.run_pipeline()
    assert not (project_dirs / "processed" / "daily_clean.parquet").exists()


def test_stage1_reads_raw_marks_source_and_is_idempotent(project_dirs, mock_raw):
    daily, intraday = mock_raw
    daily.to_parquet(project_dirs / "raw" / run_stage1.DAILY_RAW_FILE)
    intraday.to_parquet(project_dirs / "raw" / run_stage1.INTRADAY_RAW_FILE)
    processed = project_dirs / "processed"
    processed.mkdir()
    (processed / "regime_predictions.parquet").touch()  

    for _ in range(2):
        run_stage1.run_pipeline()

    assert len(read_parquet_optimized(processed / "daily_clean.parquet")) == len(daily)
    assert len(read_parquet_optimized(processed / "intraday_1m_clean.parquet")) == len(intraday)
    assert read_data_source(processed)["is_mock"] is False
    assert not (processed / "regime_predictions.parquet").exists()


# Xử lý theo từng mã 

def test_spike_filter_handles_interleaved_symbols():
    times = pd.date_range("2024-01-02 09:30", periods=20, freq="1min")
    df = pd.concat([
        pd.DataFrame({"symbol": s, "time": times, "close": p})
        for s, p in [("DJI", 1200.0), ("AAPL", 90.0), ("NVDA", 27.0)]
    ]).sort_values(["time", "symbol"], ignore_index=True)
    df.loc[(df["symbol"] == "NVDA") & (df["time"] == times[10]), "close"] = 40.0

    out = filter_price_spikes(df)
    assert out["symbol"].value_counts().to_dict() == {"DJI": 20, "AAPL": 20, "NVDA": 19}


def test_session_labels_at_closing_marks():
    df = pd.DataFrame({"time": pd.to_datetime(["2024-01-02 09:30", "2024-01-02 16:00"])})
    assert filter_trading_hours(df)["session"].tolist() == ["REGULAR", "REGULAR"]


def test_bars_never_mix_symbols_and_use_real_high_low(mock_raw):
    daily, intraday = mock_raw
    clean = apply_adj_factor_to_intraday(intraday, calculate_daily_adj_factor(daily))
    for kind in ["volume", "dollar"]:
        bars = construct_bars_by_symbol(clean, kind=kind)
        assert set(bars["symbol"]) == set(daily["symbol"])
        assert (bars["high"] / bars["low"]).max() < 1.15
    for symbol, group in bars.groupby("symbol"):
        source = prepare_adjusted_intraday(clean, symbol)
        assert group["volume"].sum() == source["volume"].sum()
        assert group["high"].max() == pytest.approx(source["high"].max())
        assert group["dollar_value"].sum() == pytest.approx(source["dollar_value"].sum())
        assert 20 <= len(group) / 35 <= 40  # mục tiêu 30 bars mỗi phiên


def test_bar_count_hits_target_when_minute_volume_is_incomplete(mock_raw):
    _, intraday = mock_raw
    partial = intraday[intraday["symbol"] == intraday["symbol"].iloc[0]].copy()
    n_full = len(construct_bars_by_symbol(partial, kind="dollar"))
    partial["volume"] = partial["volume"] * 0.6  # nguồn chỉ ghi 60% khối lượng
    assert abs(len(construct_bars_by_symbol(partial, kind="dollar")) - n_full) <= 1


def test_intraday_adjustment_follows_daily_factor():
    daily = pd.DataFrame({"symbol": ["NVDA", "NVDA"], "date": ["2024-01-02", "2024-01-03"], "close": [40.0, 20.0], "adj_close": [20.0, 20.0]})
    intraday = pd.DataFrame({"symbol": "NVDA", "time": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "close": [40.0, 20.0]})
    out = apply_adj_factor_to_intraday(intraday, calculate_daily_adj_factor(daily))
    assert out["adj_close"].tolist() == [20.0, 20.0]


def test_last_n_sessions():
    df = pd.DataFrame({"time": pd.date_range("2024-01-01 10:00", periods=40, freq="D")})
    out = last_n_sessions(df, 30)
    assert len(out) == 30
    assert out["time"].min() == pd.Timestamp("2024-01-11 10:00")


# Volatility benchmark

def test_realized_volatility_formula():
    df = pd.DataFrame({
        "symbol": "AAPL",
        "time": pd.to_datetime(["2024-01-02 09:00", "2024-01-02 09:05"]).tz_localize("America/New_York"),
        "open": [100.0, 101.0], "close": [101.0, 102.0]
    })
    rv = calculate_realized_volatility_5m(df)
    expected = np.sqrt((np.log(1.01) ** 2 + np.log(102 / 101) ** 2) * SETTINGS.TRADING_DAYS)
    assert rv.loc[0, "realized_vol_5m"] == pytest.approx(expected)
    assert rv.loc[0, "date"] == pd.Timestamp("2024-01-02")


def test_rolling_benchmark_includes_overnight_gap():
    index = pd.date_range("2024-01-01", periods=3)
    daily = pd.DataFrame({"open": [100.0, 102.0, 100.0], "close": 100.0}, index=index)
    rv = pd.Series(0.2, index=index)
    without = rolling_realized_benchmark(daily, rv, 2, include_overnight=False)
    with_gap = rolling_realized_benchmark(daily, rv, 2, include_overnight=True)
    assert without.iloc[-1] == pytest.approx(0.2)
    assert with_gap.iloc[-1] == pytest.approx(np.sqrt(0.04 + np.log(1.02) ** 2 * SETTINGS.TRADING_DAYS / 2))


def test_stage5_evaluates_with_timezone_aware_intraday(tmp_path):
    daily, intraday = generate_mock_data(start="2024-01-01", end="2024-12-31", intraday_sessions=60)
    clean = apply_adj_factor_to_intraday(intraday, calculate_daily_adj_factor(daily))
    save_parquet_partitioned(clean, tmp_path / "i.parquet", partition_cols=["symbol"])
    rv = run_stage5.realized_volatility_for_symbol(read_parquet_optimized(tmp_path / "i.parquet"), "DJI")
    estimates = run_stage5.compute_estimators(get_symbol_daily(daily, "DJI"))
    report = run_stage5.evaluate_against_realized(estimates, rv)

    assert len(rv) == 60
    assert set(report["estimator"]) == {"vol_c2c_20", "vol_yang_zhang_20", "vol_parkinson_20", "vol_rs_20"}
    assert report["bias_mean_error"].abs().max() < 0.08


# Hurst

def test_rolling_hurst_covers_last_session():
    index = pd.bdate_range("2024-01-01", periods=60)
    s = pd.Series(np.random.default_rng(0).normal(size=60), index=index)
    out = compute_rolling_hurst(s, window=50, step=1)
    assert len(out) == 11
    assert out.index[-1] == index[-1]


def test_mfdfa_recovers_binomial_cascade():
    q = np.array([-2.0, -1.0, 1.0, 2.0])
    h = mfdfa(generate_binomial_cascade(12, 0.6), q_list=q)["h_q"]
    np.testing.assert_allclose(h, binomial_cascade_hq(q, 0.6), atol=0.1)


def test_rs_confidence_interval_follows_persistent_series():
    h, det = rs_hurst(generate_fgn(1500, H=0.8, seed=1), bootstrap_ci=True, n_boot=60)
    assert 0.6 < det["ci_lower"] < det["ci_upper"]
    assert det["ci_lower"] < h < det["ci_upper"] + 0.05


# Structural breaks

def test_sup_f_controls_false_positives():
    rng = np.random.default_rng(1)
    rejects = [quandt_andrews_sup_f(pd.Series(rng.normal(size=250)), n_boot=99)["p_value"] < 0.05 for _ in range(200)]
    assert np.mean(rejects) < 0.11  # p-value F thường cho khoảng 0.40


def test_cusum_detects_volatility_shift_but_not_noise():
    rng = np.random.default_rng(2)
    shifted = [cusum_ols_breaks(pd.Series(np.r_[rng.normal(0, 1, 150), rng.normal(0, 2, 150)]))["is_break"] for _ in range(20)]
    noise = [cusum_ols_breaks(pd.Series(rng.normal(size=300)))["is_break"] for _ in range(100)]
    assert np.mean(shifted) > 0.9
    assert np.mean(noise) < 0.15


def test_pelt_ignores_autocorrelated_noise():
    rng = np.random.default_rng(3)
    false_alarms = 0
    for _ in range(10):
        noise = np.zeros(600)
        for t in range(1, 600):
            noise[t] = 0.8 * noise[t - 1] + rng.normal()
        false_alarms += bool(detect_pelt_breaks(pd.Series(noise), model="l2", autocorr_adjust=True)["bkps"])
    assert false_alarms <= 2


# Regime

def test_flat_market_is_sideways_and_trends_are_kept():
    prices = pd.Series(np.r_[np.linspace(100, 150, 100), np.tile([150, 148, 151, 149], 50), np.linspace(149, 100, 100)])
    labels = lunde_timmermann_labels(prices)
    assert (labels.iloc[110:290] == 1).all()
    assert (labels.iloc[10:70] == 2).all()
    assert (labels.iloc[330:] == 0).all()


def test_hmm_filter_is_causal():
    rng = np.random.default_rng(4)
    X = np.column_stack([
        np.r_[rng.normal(-0.02, 0.02, 100), rng.normal(0.0, 0.005, 100), rng.normal(0.02, 0.01, 100)],
        rng.uniform(0.1, 0.3, 300)
    ])
    model = GaussianHMMRegimeDetector().fit(X[:200])
    np.testing.assert_allclose(model.predict_proba(X)[:250], model.predict_proba(X[:250]))


def test_short_samples_do_not_report_fake_precision():
    y = np.array([2] * 11)
    assert np.isnan(block_bootstrap_ci(y, y)).all()
    assert np.isnan(compute_detection_latency(y, y))


def test_monthly_regimes_skip_warmup():
    close = pd.Series(np.linspace(100, 200, 300), index=pd.bdate_range("2023-01-02", periods=300))
    monthly = monthly_rule_regimes(close)
    assert (monthly == 2).all()
    assert monthly.index[0] == close.index[209].strftime("%Y-%m")


def test_walk_forward_trains_only_on_earlier_years():
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2019-01-01", "2023-12-31")
    ret = rng.normal(0.0003, 0.01, len(index))
    close = pd.Series(100 * np.exp(np.cumsum(ret)), index=index)
    df = pd.DataFrame({"return": ret, "volatility": np.abs(rng.normal(0.15, 0.03, len(index)))}, index=index)
    df["teacher_label"] = lunde_timmermann_labels(close)
    df["pred_ma200"] = 2

    def run(frame, prices):
        return walk_forward_predictions(frame, prices, ["return", "volatility"], last_test_year=2022)

    base = run(df, close)
    assert sorted(base["test_year"].unique()) == [2021, 2022]  # cần 500 phiên train, dừng trước 2023

    changed, changed_close = df.copy(), close.copy()
    future = index.year >= 2022
    changed.loc[future, ["return", "volatility"]] = [0.05, 0.9]
    changed.loc[future, "teacher_label"] = 0
    changed_close[future] = 10.0
    altered = run(changed, changed_close)
    pd.testing.assert_frame_equal(base[base["test_year"] == 2021], altered[altered["test_year"] == 2021])


def test_trend_features_are_causal():
    close = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 400))),
                      index=pd.bdate_range("2020-01-01", periods=400))
    changed = close.copy()
    changed.iloc[300:] *= 3
    pd.testing.assert_frame_equal(trend_features(close).iloc[:300], trend_features(changed).iloc[:300])


def test_majority_label_ignores_prices_after_train():
    index = pd.bdate_range("2020-01-01", periods=400)
    # Tăng 25%, rồi giảm dần 18% tới hết train: tới lúc đó chưa đủ 20% để gọi là Bear
    train_part = np.concatenate([np.linspace(100, 125, 100), np.linspace(125, 102, 200)])
    crash = pd.Series(np.concatenate([train_part, np.linspace(101, 60, 100)]), index=index)
    rally = pd.Series(np.concatenate([train_part, np.linspace(103, 180, 100)]), index=index)
    train_index = index[:300]

    assert lunde_timmermann_labels(crash)[train_index].mode()[0] == 0  # nhãn chuỗi đầy đủ nhìn thấy cú giảm sau train
    assert majority_label(crash, train_index) == majority_label(rally, train_index) == 2


def test_config_selection_ignores_holdout_year(monkeypatch):
    import src.regimes as regimes
    monkeypatch.setattr(regimes, "HMM_CONFIGS", {"goc": ["return", "volatility"], "xu_huong": ["dist_ma200", "volatility"]})
    rng = np.random.default_rng(5)
    index = pd.bdate_range("2018-01-01", "2022-12-31")
    ret = rng.normal(0.0003, 0.012, len(index))
    close = pd.Series(100 * np.exp(np.cumsum(ret)), index=index)
    df = pd.DataFrame({"return": ret, "volatility": np.abs(rng.normal(0.15, 0.03, len(index)))}, index=index)
    df = df.join(trend_features(close))
    df["teacher_label"], df["pred_ma200"] = lunde_timmermann_labels(close), 2
    df = df.dropna()

    best, table, wf = select_hmm_config(df, close, last_test_year=2021, min_train_sessions=400, seeds=(1, 101))
    changed, changed_close = df.copy(), close.copy()
    holdout = changed.index.year == 2022
    changed.loc[holdout, ["volatility", "dist_ma200"]] = 9.0
    changed.loc[holdout, "teacher_label"] = 0
    changed_close[changed_close.index.year == 2022] = 1.0
    best_changed, table_changed, _ = select_hmm_config(changed, changed_close, last_test_year=2021, min_train_sessions=400, seeds=(1, 101))
    assert best == best_changed
    pd.testing.assert_frame_equal(table, table_changed)

    # Dự đoán trả về là trung bình xác suất của các seed, không phải của riêng seed đầu
    runs = [walk_forward_predictions(df, close, regimes.HMM_CONFIGS[best], 2021, 400, seed) for seed in (1, 101)]
    expected = np.mean([r[PROB_COLUMNS].to_numpy() for r in runs], axis=0)
    np.testing.assert_allclose(wf[PROB_COLUMNS].to_numpy(), expected)
    assert (wf["pred_hmm_filtered"].to_numpy() == expected.argmax(axis=1)).all()


def test_seed_probabilities_are_causal_and_normalized():
    X = np.random.default_rng(7).normal(size=(400, 2))
    changed = X.copy()
    changed[350:] += 5
    base, info = seed_filtered_probabilities(X[:300], X, seeds=(1, 101))
    altered, _ = seed_filtered_probabilities(X[:300], changed, seeds=(1, 101))
    assert base.shape == (2, 400, 3)
    assert info["fits"].tolist() == [20, 20]
    np.testing.assert_allclose(base.sum(axis=2), 1.0)
    np.testing.assert_allclose(base[:, :350], altered[:, :350])


def test_em_decrease_is_counted_and_only_that_warning_is_hidden(monkeypatch, caplog):
    import logging
    import src.regimes as regimes
    logger = logging.getLogger("hmmlearn.base")

    class FakeHMM(regimes.GaussianHMM):
        """Khởi tạo 0 có likelihood cao nhất nhưng giảm 5 ở vòng cuối; khởi tạo 1 ổn định."""
        def fit(self, X):
            super().fit(X)
            self.monitor_.history.extend([10.0, 5.0] if self.random_state == 0 else [10.0, 11.0])
            logger.warning("Model is not converging.  Current: 5")
            logger.warning("canh bao khac")
            return self

        def score(self, X):
            return -self.random_state

    monkeypatch.setattr(regimes, "GaussianHMM", FakeHMM)
    X = np.random.default_rng(0).normal(size=(200, 2))
    info = GaussianHMMRegimeDetector(random_state=0, n_init=2).fit(X).fit_info_
    assert (info["fits"], info["unstable_fits"], info["selected_drop"]) == (2, 1, 5.0)
    messages = [r.getMessage() for r in caplog.records]
    assert "canh bao khac" in messages
    assert not any(m.startswith("Model is not converging") for m in messages)
    assert not logger.filters


@pytest.mark.filterwarnings("error")
def test_balanced_accuracy_matches_sklearn_without_warnings():
    import warnings
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(2)
    for classes in ([0, 1, 2], [0, 2], [2]):
        true, pred = pd.Series(rng.choice(classes, 100)), pd.Series(rng.integers(0, 3, 100))
        for p in (pred, true):
            score = evaluate_regime_predictions(true, p)["balanced_accuracy"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert score == pytest.approx(balanced_accuracy_score(true, p))


def _garch(rng, n=1500):
    """GARCH(1,1) dừng: biến động đi theo cụm nhưng không có điểm gãy cấu trúc."""
    z, out, h = rng.standard_normal(n + 300), np.empty(n + 300), 1.0
    for t in range(n + 300):
        out[t] = np.sqrt(h) * z[t]
        h = 0.04 + 0.10 * out[t] ** 2 + 0.86 * h
    return pd.Series(out[300:])


def test_volatility_break_tests_do_not_fire_on_garch():
    rng = np.random.default_rng(11)
    paths = [_garch(rng) for _ in range(60)]
    assert np.mean([cusum_ols_breaks(p)["is_break"] for p in paths]) <= 0.15
    assert np.mean([chow_test_volatility(p, 750)["is_break"] for p in paths]) <= 0.20
    log_abs = [np.log(p.abs() + 1e-6) for p in paths]
    assert np.mean([bool(detect_pelt_breaks(p, "l2", 20, 2.0, True)["bkps"]) for p in log_abs[:20]]) <= 0.15


def test_corrupted_minute_volume_is_flagged():
    daily, intraday = generate_mock_data(start="2024-01-01", end="2024-03-29", intraday_sessions=20)
    assert check_intraday_volume(intraday, daily)["reliable"].all()

    broken = intraday.copy()
    rows = broken.index[(broken["symbol"] == "AAPL") & (broken["time"].dt.strftime("%H:%M") == "11:00")][:5]
    broken.loc[rows, "volume"] = 10_000_000
    quality = check_intraday_volume(broken, daily).set_index("symbol")
    assert quality.loc["AAPL", "bad_sessions"] == 5
    assert quality.index[~quality["reliable"]].tolist() == ["AAPL"]


def test_same_frequency_bars_exclude_overnight_gap():
    time = pd.DatetimeIndex([*pd.date_range("2024-01-02 09:30", periods=20, freq="1min"),
                             *pd.date_range("2024-01-03 09:30", periods=20, freq="1min")])
    close = np.r_[np.full(20, 100.0), np.full(20, 200.0)]
    df = pd.DataFrame({"time": time, "open": close, "high": close, "low": close, "close": close, "volume": 1})
    bars = construct_time_bars(df, 5)
    assert len(bars) == 8
    assert (intraday_bar_returns(bars) == 0).all()


def test_hurst_null_band_contains_half_and_excludes_strong_memory():
    band = hurst_null_band(np.random.default_rng(4).normal(size=1500), n_sim=100)
    assert band["low"] < 0.5 < band["high"]
    assert rs_hurst(generate_fgn(1500, H=0.8))[0] > band["high"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

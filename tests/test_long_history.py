"""Kiểm thử phần đánh giá HMM trên lịch sử dài."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.long_history import FIXED_CONFIG, bear_episodes, build_features, combine_seeds, episode_table
from src.regimes import HMM_CONFIGS, PROB_COLUMNS


def _prices(n=700, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({
        "open": open_, "close": close,
        "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996
    }, index=pd.bdate_range("2000-01-03", periods=n))


def test_features_do_not_use_future_prices():
    prices = _prices()
    changed = prices.copy()
    changed.iloc[600:] *= 1.5
    cols = sorted({c for config in HMM_CONFIGS.values() for c in config}) + ["pred_ma200"]
    before, after = build_features(prices), build_features(changed)
    cut = prices.index[599]
    pd.testing.assert_frame_equal(before.loc[:cut, cols], after.loc[:cut, cols])


def test_c2c_variant_ignores_open_high_low():
    prices = _prices()
    changed = prices.assign(open=prices["close"], high=prices["close"], low=prices["close"])
    cols = HMM_CONFIGS[FIXED_CONFIG]
    pd.testing.assert_frame_equal(
        build_features(prices, "c2c", with_hurst=False)[cols], build_features(changed, "c2c", with_hurst=False)[cols]
    )


def test_episode_table_measures_delay_and_loss():
    idx = pd.bdate_range("2000-01-03", periods=10)
    close = pd.Series([100, 95, 90, 80, 70, 60, 65, 70, 75, 80], index=idx, dtype=float)
    labels = [2, 0, 0, 0, 0, 0, 2, 2, 2, 2]
    wf = pd.DataFrame({
        "teacher_label": labels,
        "pred_hmm_filtered": [2, 2, 2, 0, 0, 0, 0, 0, 2, 2],
        "pred_ma200": [2] * 10
    }, index=idx)
    assert [len(e) for e in bear_episodes(wf["teacher_label"])] == [5]
    row = episode_table(wf, close).iloc[0]
    assert np.isclose(row["Mức giảm"], -0.4)
    assert np.isclose(row["HMM nhận ra"], 0.6)
    assert row["HMM trễ"] == 2 and row["HMM đã báo sẵn"] == 0
    assert np.isclose(row["HMM đã giảm khi báo"], 0.5)
    assert row["HMM báo Bear sau khi hết"] == 2
    assert row["MA200 nhận ra"] == 0 and np.isnan(row["MA200 trễ"])


def test_combine_seeds_averages_probabilities():
    a = pd.DataFrame([[0.9, 0.1, 0.0]], columns=PROB_COLUMNS).assign(pred_hmm_filtered=0)
    b = pd.DataFrame([[0.0, 0.1, 0.9]], columns=PROB_COLUMNS).assign(pred_hmm_filtered=2)
    c = pd.DataFrame([[0.2, 0.1, 0.7]], columns=PROB_COLUMNS).assign(pred_hmm_filtered=2)
    out = combine_seeds([a, b, c])
    assert np.allclose(out[PROB_COLUMNS].to_numpy(), [[1.1 / 3, 0.1, 1.6 / 3]])
    assert out["pred_hmm_filtered"].iloc[0] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

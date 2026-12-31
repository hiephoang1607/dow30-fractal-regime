"""Kiểm thử độ nhạy của ngưỡng nhãn."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.label_sensitivity import BASE, label_grid, low_vol_rule, score_labels
from src.regimes import RuleBasedMA200Baseline, lunde_timmermann_labels


def _close(n=900, seed=1):
    r = np.random.default_rng(seed).normal(0.0003, 0.012, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2000-01-03", periods=n))


def test_grid_contains_report_thresholds_once():
    assert len(label_grid()) == 39 and label_grid().count(BASE) == 1


def test_zero_range_removes_the_sideways_rule_but_not_the_start():
    close = _close()
    labels = lunde_timmermann_labels(close, 0.15, 60, 0.0)
    first = int(np.argmax(labels.to_numpy() != 1))
    assert (labels.iloc[first:] != 1).all()


def test_low_vol_rule_is_causal_and_only_adds_sideways():
    close = _close()
    changed = close.copy()
    changed.iloc[700:] *= np.linspace(1, 3, 200)
    ma = RuleBasedMA200Baseline().predict(close)
    a, b = low_vol_rule(close, ma), low_vol_rule(changed, ma)
    assert a.iloc[:700].equals(b.iloc[:700])
    assert set(a[a != ma]) == {1}


def test_perfect_prediction_scores_one_and_bear_metric_ignores_sideways():
    close = _close()
    true = lunde_timmermann_labels(close, *BASE)
    bear_only = true.where(true == 0, 2)
    row = score_labels(close, pd.DataFrame({"hmm": true, "ma200": bear_only, "ma200_vol": true}), BASE)
    assert row["BA HMM"] == 1 and row["BA MA200"] < 1
    assert row["BA Bear HMM"] == row["BA Bear MA200"] == 1 and row["diff BA Bear"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

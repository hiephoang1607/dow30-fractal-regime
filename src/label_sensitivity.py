"""
Độ nhạy của kết luận về HMM với ngưỡng gán nhãn tham chiếu.

HMM học không giám sát và MA200 là quy tắc cố định, nên dự đoán của cả hai KHÔNG phụ thuộc nhãn: chỉ cần gán lại
nhãn rồi chấm lại dự đoán đã lưu. (Cấu hình HMM được giữ nguyên, không chọn lại theo từng bộ nhãn.)
Lưới ngưỡng được chốt trước khi xem kết quả. sideways_range = 0 nghĩa là bỏ hẳn quy tắc Sideways.
"""
from itertools import product
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.regimes import _balanced_accuracy, balanced_accuracy_diff_ci, lunde_timmermann_labels
from src.volatility import close_to_close_volatility

TREND = (0.15, 0.20, 0.25)
WINDOW = (40, 60, 90)
RANGE = (0.04, 0.05, 0.06, 0.08)
BASE = (0.20, 60, 0.05)
LOW_VOL_QUANTILE = 1 / 3


def label_grid() -> List[Tuple[float, int, float]]:
    """36 bộ ngưỡng có Sideways và 3 bộ không có."""
    return list(product(TREND, WINDOW, RANGE)) + [(t, 60, 0.0) for t in TREND]


def low_vol_rule(close: pd.Series, ma200: pd.Series) -> pd.Series:
    """
    Mốc đơn giản có báo Sideways: như MA200, nhưng báo Sideways khi biến động 20 phiên nằm trong một phần ba
    thấp nhất của lịch sử tới ngày đó. Không dùng tương lai và không dùng ngưỡng của nhãn.
    """
    vol = close_to_close_volatility(close, window=20)
    calm = vol < vol.expanding(min_periods=250).quantile(LOW_VOL_QUANTILE)
    return ma200.where(~calm.reindex(ma200.index), 1)


def score_labels(close: pd.Series, preds: pd.DataFrame, params: Tuple[float, int, float]) -> dict:
    """Chấm các cột hmm, ma200, ma200_vol của preds với nhãn sinh từ params."""
    trend, window, width = params
    true = lunde_timmermann_labels(close, trend, window, width).reindex(preds.index).to_numpy()
    hmm, ma, rule = (preds[c].to_numpy() for c in ("hmm", "ma200", "ma200_vol"))
    bear = true == 0
    row = {"trend": trend, "window": window, "range": width}
    for k, name in enumerate(["Bear", "Sideways", "Bull"]):
        row[f"share {name}"] = (true == k).mean()
        for model, pred in (("HMM", hmm), ("MA200", ma), ("MA200+vol", rule)):
            row[f"recall {name} {model}"] = (pred[true == k] == k).mean() if (true == k).any() else np.nan
    for model, pred in (("HMM", hmm), ("MA200", ma), ("MA200+vol", rule)):
        row[f"BA {model}"] = _balanced_accuracy(true, pred)
        row[f"BA Bear {model}"] = _balanced_accuracy(bear, pred == 0)
    for name, t, p, base in (("BA", true, hmm, ma), ("BA Bear", bear, hmm == 0, ma == 0), ("BA vs vol", true, hmm, rule)):
        row[f"diff {name}"] = _balanced_accuracy(t, p) - _balanced_accuracy(t, base)
        row[f"diff {name} low"], row[f"diff {name} high"] = balanced_accuracy_diff_ci(t, [p], base)
    return row


def plot_sensitivity(table: pd.DataFrame):
    """Mỗi chấm là một bộ ngưỡng: chênh lệch HMM trừ MA200 theo điểm ba trạng thái và theo riêng Bear."""
    import matplotlib.pyplot as plt
    from src.figures import BLUE, GRAY, ORANGE, STYLE, _number

    samples = list(dict.fromkeys(table["sample"]))
    panels = {"diff BA": "Điểm ba trạng thái", "diff BA Bear": "Chỉ hỏi Bear hay không"}
    rng = np.random.default_rng(0)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharex=True, sharey=True)
        for ax, (col, title) in zip(axes, panels.items()):
            for i, sample in enumerate(samples):
                part = table[table["sample"] == sample]
                for has, color, marker, label in ((True, BLUE, "o", "Có quy tắc Sideways (36 bộ ngưỡng)"),
                                                  (False, ORANGE, "D", "Không có quy tắc Sideways (3 bộ)")):
                    x = part.loc[(part["range"] > 0) == has, col]
                    ax.scatter(x, i + rng.uniform(-0.18, 0.18, len(x)), s=30, color=color, marker=marker, alpha=0.75,
                               edgecolor="white", linewidth=0.5, label=label if i == 0 else None)
                base = part.loc[part["base"], col]
                ax.scatter(base, [i], s=90, marker="|", color="black", linewidth=2, zorder=3,
                           label="Ngưỡng của báo cáo" if i == 0 else None)
            ax.axvline(0, color=GRAY, lw=1)
            ax.set_title(title)
            ax.xaxis.set_major_formatter(_number(1))
            ax.set_xlabel("HMM trừ MA200 (balanced accuracy)")
        axes[0].set_yticks(range(len(samples)), samples)
        axes[0].invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="lower center", labelcolor=GRAY)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig

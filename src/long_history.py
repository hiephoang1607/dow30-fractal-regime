"""
Đánh giá lại HMM trên lịch sử dài (nhiều giai đoạn Bear), tách riêng khỏi kết quả của giai đoạn 6.

Quy tắc chốt trước khi xem kết quả:
- Cấu hình chính là cấu hình đã thắng trên 2018-2024 (FIXED_CONFIG). Các năm trước 2018 chưa từng được
  dùng để chọn cấu hình, nên là mẫu kiểm tra mới cho nó.
- Năm 2025 (hold-out đã dùng) và 2026 (để dành) không được chấm điểm ở đây.
- Walk-forward, seed, số điểm khởi tạo và nhãn tham chiếu giữ nguyên như giai đoạn 6.
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.fractal import compute_rolling_hurst
from src.regimes import (
    HMM_CONFIGS, HMM_SEEDS, PROB_COLUMNS, RuleBasedMA200Baseline, _balanced_accuracy,
    balanced_accuracy_diff_ci, evaluate_regime_predictions, lunde_timmermann_labels, trend_features
)
from src.volatility import close_to_close_volatility, yang_zhang_volatility

FIXED_CONFIG = "ma200+doc+vol"
LAST_TEST_YEAR = 2024
SELECTION_START_YEAR = 2018      # từ năm này trở đi dữ liệu đã được dùng để chọn cấu hình
MIN_TRAIN = 500

# Mã Yahoo -> ngày bắt đầu. S&P 500 chỉ có giá đóng cửa trước 1962 và cách ghi cao/thấp đổi năm 1982,
# nên chỉ được chạy với biến động close-to-close.
INDICES = {"DJI": ("^DJI", "1992-01-01"), "IXIC": ("^IXIC", "1971-01-01"), "GSPC": ("^GSPC", "1950-01-01")}
MODEL_COLUMNS = {"HMM": "pred_hmm_filtered", "MA200": "pred_ma200", "Phổ biến nhất": "pred_majority"}


def build_features(daily: pd.DataFrame, vol: str = "yang_zhang", with_hurst: bool = True) -> pd.DataFrame:
    """Đặc trưng, nhãn tham chiếu và mốc MA200 như run_stage6. vol: "yang_zhang" hoặc "c2c"."""
    df = daily[["open", "high", "low", "close"]].astype("float64").copy()
    df["return"] = df["close"].pct_change()
    df["volatility"] = (
        yang_zhang_volatility(df["open"], df["high"], df["low"], df["close"], window=20)
        if vol == "yang_zhang" else close_to_close_volatility(df["close"], window=20)
    )
    if with_hurst:
        df["hurst"] = compute_rolling_hurst(df["return"].dropna(), window=250, step=1)["hurst"].reindex(df.index)
    df["teacher_label"] = lunde_timmermann_labels(df["close"])
    df["pred_ma200"] = RuleBasedMA200Baseline(window=200, slope_window=10).predict(df["close"])
    df = df.join(trend_features(df["close"]))
    # Bỏ 250 phiên đầu cả khi không tính Hurst, để mọi cấu hình có cùng mẫu
    return df.iloc[250:].dropna()


def combine_seeds(runs: List[pd.DataFrame]) -> pd.DataFrame:
    """Gộp các seed bằng trung bình xác suất, như giai đoạn 6."""
    out = runs[0].copy()
    out[PROB_COLUMNS] = np.mean([r[PROB_COLUMNS].to_numpy() for r in runs], axis=0)
    out["pred_hmm_filtered"] = out[PROB_COLUMNS].to_numpy().argmax(axis=1)
    return out


def bear_episodes(labels: pd.Series) -> List[pd.DatetimeIndex]:
    """Các đoạn Bear liên tục của nhãn tham chiếu."""
    run = (labels != labels.shift()).cumsum()
    return [g.index for _, g in labels.groupby(run) if g.iloc[0] == 0]


def episode_table(wf: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """
    Mỗi giai đoạn Bear một dòng: mức giảm, tỷ lệ phiên được nhận ra, số phiên tới lần báo Bear đầu tiên,
    phần mức giảm đã xảy ra trước lần báo đó, và số phiên còn báo Bear liên tục sau khi kết thúc.
    "đã báo sẵn" là số phiên mô hình đã báo Bear liên tục trước khi giai đoạn bắt đầu; khi lớn hơn 0 thì
    trễ = 0 là do báo động có từ trước, không phải phát hiện nhanh. Một giai đoạn có thể kết thúc trước đáy
    nếu quy tắc Sideways ghi đè phần còn lại.
    """
    rows = []
    for days in bear_episodes(wf["teacher_label"]):
        start = close.index.get_loc(days[0])
        peak = close.iloc[max(start - 1, 0)]
        total = close[days[-1]] / peak - 1
        row = {"Bắt đầu": days[0], "Kết thúc": days[-1], "Số phiên": len(days), "Mức giảm": total}
        after = wf.loc[wf.index > days[-1]]
        for name in ("HMM", "MA200"):
            pred = wf[MODEL_COLUMNS[name]]
            hits = days[(pred[days] == 0).to_numpy()]
            row[f"{name} nhận ra"] = len(hits) / len(days)
            before = (pred[wf.index < days[0]] == 0).to_numpy()[::-1]
            row[f"{name} đã báo sẵn"] = len(before) if before.all() else int(np.argmin(before))
            row[f"{name} trễ"] = days.get_loc(hits[0]) if len(hits) else np.nan
            row[f"{name} đã giảm khi báo"] = (close[hits[0]] / peak - 1) / total if len(hits) else np.nan
            tail = (after[MODEL_COLUMNS[name]] == 0).to_numpy()
            still = len(tail) if tail.all() else int(np.argmin(tail))
            row[f"{name} báo Bear sau khi hết"] = still if len(hits) and pred[days[-1]] == 0 else 0
        rows.append(row)
    return pd.DataFrame(rows)


def score_table(wf: pd.DataFrame, periods: Dict[str, tuple]) -> pd.DataFrame:
    """Điểm của HMM và các mốc theo từng khoảng năm, kèm recall từng lớp và độ chính xác khi báo Bear."""
    rows = []
    for period, (first, last) in periods.items():
        part = wf[wf["test_year"].between(first, last)]
        if part.empty:
            continue
        true = part["teacher_label"].to_numpy()
        for name, col in MODEL_COLUMNS.items():
            pred = part[col].to_numpy()
            rep = evaluate_regime_predictions(part["teacher_label"], part[col], name)
            row = {"Giai đoạn": period, "Mô hình": name, "Số phiên": len(part),
                   "Số Bear": len(bear_episodes(part["teacher_label"])),
                   "Accuracy": rep["accuracy"], "Balanced accuracy": rep["balanced_accuracy"],
                   "BA Bear/không Bear": _balanced_accuracy(true == 0, pred == 0), "Macro F1": rep["macro_f1"], "Chuyển giả": rep["false_switch_count"]}
            for k, label in enumerate(["Bear", "Sideways", "Bull"]):
                row[f"Recall {label}"] = (pred[true == k] == k).mean() if (true == k).any() else np.nan
            row["Precision Bear"] = (true[pred == 0] == 0).mean() if (pred == 0).any() else np.nan
            row["Tỷ lệ báo Bear"] = (pred == 0).mean()
            if name == "HMM":
                low, high = balanced_accuracy_diff_ci(true, [pred], part["pred_ma200"].to_numpy())
                row["Chênh BA với MA200"] = rep["balanced_accuracy"] - evaluate_regime_predictions(
                    part["teacher_label"], part["pred_ma200"])["balanced_accuracy"]
                row["Chênh CI thấp"], row["Chênh CI cao"] = low, high
                # Chỉ hỏi "Bear hay không": tách khỏi phần điểm có được nhờ nhận ra Sideways
                bear, ma200_bear = true == 0, part["pred_ma200"].to_numpy() == 0
                if bear.any() and not bear.all():
                    low, high = balanced_accuracy_diff_ci(bear, [pred == 0], ma200_bear)
                    row["Chênh BA Bear/không Bear"] = (
                        _balanced_accuracy(bear, pred == 0) - _balanced_accuracy(bear, ma200_bear))
                    row["Chênh Bear CI thấp"], row["Chênh Bear CI cao"] = low, high
            rows.append(row)
    return pd.DataFrame(rows)


def plot_regime_timeline(wf: pd.DataFrame, close: pd.Series, title: str):
    """Đường giá (thang log) với các giai đoạn Bear tô nền, và ba dải trạng thái: nhãn tham chiếu, HMM, MA200."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.dates import date2num
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, NullLocator
    from src.figures import BLUE, GRAY, RED, STYLE, _number

    names, colors = ["Bear", "Sideways", "Bull"], [RED, "#D9D9D9", BLUE]
    price = close.reindex(wf.index)
    with plt.rc_context(STYLE):
        fig, (top, low) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True, height_ratios=[2.6, 1.1])
        top.plot(price.index, price, color="#333333", lw=1.1)
        for days in bear_episodes(wf["teacher_label"]):
            top.axvspan(days[0], days[-1], color=RED, alpha=0.15, lw=0)
        top.set_yscale("log")
        ticks = [v for v in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000)
                 if price.min() * 0.9 <= v <= price.max() * 1.1]
        top.yaxis.set_major_locator(FixedLocator(ticks))
        top.yaxis.set_minor_locator(NullLocator())
        top.yaxis.set_major_formatter(_number())
        top.set_ylabel("Chỉ số (thang log)")
        top.set_title(title)
        top.margins(x=0)

        rows = np.vstack([wf["teacher_label"], wf["pred_hmm_filtered"], wf["pred_ma200"]])
        dates = date2num(wf.index)
        edges_x = np.append(dates, dates[-1] + 1)
        for i, row in enumerate(rows):
            low.pcolormesh(edges_x, [i - 0.4, i + 0.4], row[None, :], cmap=ListedColormap(colors),
                           vmin=-0.5, vmax=2.5, rasterized=True)
        low.set_yticks(range(3), ["Nhãn tham chiếu", "HMM", "MA200"])
        low.set_ylim(2.55, -0.55)
        low.grid(False)
        fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)], ncols=3,
                   loc="lower center", labelcolor=GRAY)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig

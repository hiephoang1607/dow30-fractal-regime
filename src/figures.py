"""
Module vẽ các hình tĩnh của báo cáo (matplotlib).
Mỗi hàm plot_* nhận dữ liệu đã xử lý và trả về một Figure; các script run_stage*.py lưu chúng vào figures/
bằng save_figure. Số hình theo thứ tự trong báo cáo.
"""
from pathlib import Path
from typing import Callable, Dict, Tuple
import matplotlib
matplotlib.use("Agg")  # chỉ ghi file, không cần màn hình
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import AutoDateLocator
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter, NullLocator
from scipy import stats

from src.cleaners import MIN_GOOD_SHARE
from src.config import SETTINGS

BLUE, ORANGE, GREEN, RED, GRAY = "#257DE0", "#F47230", "#00B894", "#EC4647", "#666666"
YELLOW = "#F0B429"

STYLE = {
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": "#C2C2C2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E7E7E7", "grid.linewidth": 0.7,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 190, "savefig.facecolor": "white"
}
SESSION_OPEN_MINUTE = 9 * 60 + 30


def _vi(value: float, decimals: int = 0) -> str:
    """Số theo kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn."""
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.-", ".,−"))


def _number(decimals: int = 0) -> FuncFormatter:
    return FuncFormatter(lambda v, _: _vi(v, decimals))


def _percent(decimals: int = 0) -> FuncFormatter:
    return FuncFormatter(lambda v, _: _vi(100 * v, decimals) + "%")


def save_figure(name: str, plot: Callable[..., Figure], *args, **kwargs) -> Path:
    """Vẽ plot(*args, **kwargs) theo STYLE rồi lưu thành figures/<name>.png."""
    path = SETTINGS.FIGURES_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = plot(*args, **kwargs)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
    print(f"  -> Đã lưu hình: {path}")
    return path


def plot_volume_quality(quality: pd.DataFrame, min_good_share: float = MIN_GOOD_SHARE) -> Figure:
    """Số phiên có khối lượng 1 phút bị hỏng theo mã; quality là kết quả của check_intraday_volume."""
    df = quality.sort_values(["bad_sessions", "symbol"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    for reliable, name, color in ((True, "Đáng tin", BLUE), (False, "Bị loại", ORANGE)):
        rows = df[df["reliable"] == reliable]
        ax.bar(rows.index, rows["bad_sessions"], width=0.62, color=color, label=f"{name} ({len(rows)} mã)")
    ax.set_ylabel("Số phiên hỏng")
    # Số phiên hỏng được phép phụ thuộc số phiên, nên chỉ vẽ một ngưỡng chung khi mọi mã có cùng số phiên
    if df["sessions"].nunique() == 1:
        sessions = int(df["sessions"].iloc[0])
        limit = int((1 - min_good_share) * sessions)
        ax.axhline(limit, color=GRAY, ls="--", lw=1.2)
        ax.annotate(f"Ngưỡng chấp nhận: tối đa {limit} phiên hỏng trên {sessions} ({_vi(100 * (1 - min_good_share))}%)",
                    (-0.4, limit), xytext=(0, 4), textcoords="offset points", color=GRAY, fontsize=8.5)
        ax.set_ylabel(f"Số phiên hỏng / {sessions}")
    ax.set_xticks(df.index, df["symbol"], rotation=90, fontsize=8)
    ax.set_xlim(-1, len(df))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    return fig


def plot_bars_kurtosis(kurtosis: pd.DataFrame) -> Figure:
    """Excess kurtosis của time bars và dollar bars cùng tần suất; mã có dollar bars gần chuẩn hơn xếp trên."""
    columns = ["kurtosis_time_bars", "kurtosis_dollar_bars"]
    df = kurtosis.dropna(subset=columns)
    gap = df["kurtosis_dollar_bars"].abs() - df["kurtosis_time_bars"].abs()
    df = df.loc[gap.sort_values().index].reset_index(drop=True)
    n_better = int((gap < 0).sum())

    fig, ax = plt.subplots(figsize=(7.6, max(2.5, 0.9 + 0.21 * len(df))))
    ax.hlines(df.index, df[columns[0]], df[columns[1]], color="#C2C2C2", lw=2.2, zorder=2)
    for column, name, color in zip(columns, ("Time bars cùng tần suất", "Dollar bars"), (ORANGE, BLUE)):
        ax.scatter(df[column], df.index, s=52, color=color, edgecolor="white", lw=1, zorder=3, label=name)
    low, high = df[columns].min().min(), df[columns].max().max()
    margin = 0.06 * (high - min(low, 0))
    ax.set_xlim(low - margin if low < 0 else 0, high + margin)
    ax.set_ylim(len(df) - 0.2, -0.8)
    if 0 < n_better < len(df):
        ax.axhline(n_better - 0.5, color=GRAY, ls="--", lw=1.2)
        for text, offset, va in ((f"{n_better} mã dollar bars gần chuẩn hơn", 3, "bottom"),
                                 (f"{len(df) - n_better} mã ngược lại", -3, "top")):
            ax.annotate(text, (1, n_better - 0.5), xycoords=("axes fraction", "data"), xytext=(-4, offset),
                        textcoords="offset points", ha="right", va=va, color=GRAY, fontsize=8.5)
    ax.set_yticks(df.index, df["symbol"])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(_number())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Excess kurtosis của lợi suất trong phiên (phân phối chuẩn = 0)")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1))
    return fig


def plot_intraday_volume_share(df_1m: pd.DataFrame, minutes: int = 15) -> Figure:
    """Tỷ trọng khối lượng phiên theo khung giờ, trung bình đều qua mọi mã và mọi phiên trong df_1m."""
    time = pd.to_datetime(df_1m["time"])
    slot = (time.dt.hour * 60 + time.dt.minute - SESSION_OPEN_MINUTE) // minutes
    keys = [df_1m["symbol"].astype(str), time.dt.date]
    per_slot = df_1m["volume"].groupby([*keys, slot.rename("slot")]).sum()
    share = (per_slot / per_slot.groupby(level=[0, 1]).transform("sum")).groupby(level="slot").mean()

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    centers = share.index * minutes + minutes / 2
    ax.bar(centers, share, width=0.83 * minutes, color=BLUE)
    even = minutes / 390
    ax.axhline(even, color=GRAY, ls="--", lw=1.2)
    ax.text(195, even + 0.003, f"Mức phân bổ đều: {_vi(100 * even, 1)}%", ha="center", color=GRAY, fontsize=8.5)
    for position in (0, -1):
        ax.text(centers[position], share.iloc[position] + 0.002, f"{_vi(100 * share.iloc[position], 1)}%", ha="center", fontsize=8.5)
    ticks = range(0, 391, 60)
    ax.set_xticks(ticks, [f"{(SESSION_OPEN_MINUTE + t) // 60:02d}:{(SESSION_OPEN_MINUTE + t) % 60:02d}" for t in ticks])
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(_percent())
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"Khung {minutes} phút (giờ New York)")
    ax.set_ylabel("Tỷ trọng khối lượng phiên")
    return fig


def plot_mfdfa(results: Dict[str, dict]) -> Figure:
    """h(q) và phổ f(α) của các chuỗi; results: tên chuỗi -> kết quả của src.fractal.mfdfa."""
    fig, (ax_h, ax_f) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for (name, res), color in zip(results.items(), (BLUE, ORANGE, GREEN)):
        ax_h.plot(res["q"], res["h_q"], color=color, lw=2, label=name)
        ax_f.plot(res["alpha"], res["f_alpha"], color=color, lw=2, label=f"{name}: Δα = {_vi(res['delta_alpha'], 3)}")
    ax_h.set(title="Số mũ Hurst tổng quát h(q)", xlabel="q", ylabel="h(q)")
    ax_f.set(title="Phổ đa fractal f(α)", xlabel="α", ylabel="f(α)")
    ax_h.xaxis.set_major_formatter(_number())
    ax_h.yaxis.set_major_formatter(_number(1))
    ax_f.xaxis.set_major_formatter(_number(1))
    ax_f.yaxis.set_major_formatter(_number(1))
    for ax in (ax_h, ax_f):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
    fig.tight_layout(w_pad=2)
    return fig


def plot_sup_f(result: dict) -> Figure:
    """Thống kê F tại từng ngày ứng viên; result là kết quả của quandt_andrews_sup_f."""
    sequence, best_date, sup_f = result["f_sequence"], result["best_date"], result["sup_f"]
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    ax.plot(sequence, color=BLUE, lw=1.5)
    ax.scatter([best_date], [sup_f], s=50, color=ORANGE, zorder=3)
    left_half = best_date < sequence.index[len(sequence) // 2]
    ax.annotate(f"Sup-F = {_vi(sup_f, 3)} tại {best_date:%d/%m/%Y} (p = {_vi(result['p_value'], 2)})",
                (best_date, sup_f), xytext=(9 if left_half else -9, 5), textcoords="offset points",
                ha="left" if left_half else "right", fontsize=8.5)
    ax.set_ylim(0, sup_f * 1.2)
    ax.yaxis.set_major_formatter(_number(1))
    ax.set_ylabel("F tại từng ngày")
    return fig


def plot_break_series(returns: pd.Series, log_range: pd.Series, return_breaks: list, events: Dict[str, str]) -> Figure:
    """Hai chuỗi đưa vào PELT: lợi suất (kèm trung bình từng đoạn) và log biên độ ngày, cùng các mốc sự kiện."""
    segment = np.searchsorted(pd.DatetimeIndex(sorted(return_breaks)), returns.index, side="right")
    segment_mean = returns.groupby(segment).transform("mean")

    fig, (ax_r, ax_v) = plt.subplots(2, 1, figsize=(7.6, 5.0), sharex=True)
    ax_r.plot(returns, color=BLUE, lw=0.7, label="Lợi suất")
    ax_r.plot(segment_mean, color=ORANGE, lw=2, drawstyle="steps-post", label="Trung bình đoạn")
    ax_r.set_title("Lợi suất ngày và trung bình từng đoạn theo PELT")
    limit = float(returns.abs().max())
    ax_r.set_ylim(-1.2 * limit, 1.4 * limit)
    ax_r.yaxis.set_major_formatter(_percent())
    ax_v.plot(log_range, color=BLUE, lw=0.4, alpha=0.55, label="Theo phiên")
    ax_v.plot(log_range.rolling(60).mean(), color=ORANGE, lw=2, label="Trung bình 60 phiên")
    ax_v.set_title("ln(ln(H/L)): log biên độ ngày")
    ax_v.set_ylim(log_range.min() - 0.2, log_range.max() + 1.0)
    ax_v.yaxis.set_major_formatter(_number())

    shown = {name: pd.Timestamp(date) for name, date in events.items() if returns.index[0] <= pd.Timestamp(date) <= returns.index[-1]}
    for i, (name, date) in enumerate(shown.items()):
        for ax in (ax_r, ax_v):
            ax.axvline(date, color=GRAY, ls="--", lw=1.1)
        is_last = i == len(shown) - 1
        ax_r.annotate(name, (date, -1.12 * limit), xytext=(4 if is_last else -4, 0), textcoords="offset points",
                      ha="left" if is_last else "right", fontsize=8, color=GRAY)
    for ax in (ax_r, ax_v):
        ax.legend(loc="upper left", ncol=2)
    ax_r.set_xlim(returns.index[0], returns.index[-1])
    fig.tight_layout()
    return fig


def plot_estimator_gap(gaps: pd.DataFrame, names: Dict[str, str], subtitle: str) -> Figure:
    """
    Chênh lệch estimator trừ realized volatility, mỗi chấm một mã.
    gaps: index là mã, cột là các khóa của names.
    """
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    jitter = np.random.default_rng(0)
    keys = list(names)[::-1]
    for row, key in enumerate(keys):
        values = gaps[key].dropna()
        ax.scatter(values, row + jitter.uniform(-0.14, 0.14, len(values)), s=26, color=BLUE, alpha=0.75,
                   edgecolor="white", lw=0.5, label=f"Một cổ phiếu (n = {len(gaps)})" if row == 0 else None)
        ax.plot([values.median()] * 2, [row - 0.28, row + 0.28], color=ORANGE, lw=2.5, label="Trung vị" if row == 0 else None)
    ax.axvline(0, color=GRAY, ls="--", lw=1.2)
    ax.set_yticks(range(len(keys)), [names[key] for key in keys])
    ax.xaxis.set_major_formatter(_percent())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Ước lượng trừ realized volatility 5 phút (điểm % quy năm)\n{subtitle}")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1))
    return fig


def _log_ticks(low: float, high: float) -> list:
    """Các mốc tròn trong [low, high] cho trục log."""
    decades = range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
    return [m * 10.0 ** d for d in decades for m in (1, 1.5, 2, 3, 4, 5, 7) if low <= m * 10.0 ** d <= high]


def plot_price_regimes(close: pd.Series, labels: pd.Series, name: str) -> Figure:
    """Giá đóng cửa (thang log), nền tô theo nhãn tham chiếu: Bear đỏ, Sideways vàng, Bull để trắng."""
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.plot(close, color=BLUE, lw=1.4, label=f"{name} đóng cửa")
    colors = {0: RED, 1: YELLOW}
    for _, segment in labels.groupby((labels != labels.shift()).cumsum()):
        if segment.iloc[0] in colors:
            # Tô tới phiên đầu của đoạn sau để hai đoạn liền nhau không hở
            end = min(labels.index.get_loc(segment.index[-1]) + 1, len(labels) - 1)
            ax.axvspan(segment.index[0], labels.index[end], color=colors[segment.iloc[0]], alpha=0.25, lw=0)
    low, high = 0.93 * close.min(), 1.32 * close.max()
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(FixedLocator(_log_ticks(low, 1.05 * close.max())))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(_number())
    ax.set_xlim(close.index[0], close.index[-1])
    ax.set_ylabel("Điểm (thang log)")
    handles = [ax.lines[0], Patch(color=RED, alpha=0.25, label="Bear"), Patch(color=YELLOW, alpha=0.25, label="Sideways"),
               Patch(facecolor="white", edgecolor="#C2C2C2", label="Bull (nền trắng)")]
    ax.legend(handles=handles, loc="upper left", ncol=4)
    return fig


def plot_return_distribution(returns: pd.Series, name: str) -> Figure:
    """Mật độ lợi suất ngày (thang log) so với phân phối chuẩn cùng trung bình và σ, và biểu đồ Q-Q."""
    mean, std, n = returns.mean(), returns.std(), len(returns)
    limit = float(returns.abs().max())
    fig, (ax_d, ax_q) = plt.subplots(1, 2, figsize=(7.6, 3.0))

    density, _, _ = ax_d.hist(returns, bins=100, range=(-limit, limit), density=True, color=BLUE, label=f"{name} thực tế")
    grid = np.linspace(-limit, limit, 1000)
    ax_d.plot(grid, stats.norm.pdf(grid, mean, std), color=ORANGE, lw=1.8, label="Chuẩn cùng σ")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.4 * density[density > 0].min(), 1.4 * density.max())
    ax_d.yaxis.set_major_formatter(_number(1))
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.xaxis.set_major_formatter(_percent())
    ax_d.set(title="Mật độ lợi suất ngày", xlabel="Lợi suất ngày", ylabel="Mật độ (thang log)")

    theory = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    ax_q.scatter(theory, np.sort((returns - mean) / std), s=9, color=BLUE, zorder=3)
    ax_q.plot([-4, 4], [-4, 4], color=GRAY, ls="--", lw=1.4, label="Phân phối chuẩn")
    ax_q.xaxis.set_major_formatter(_number())
    ax_q.yaxis.set_major_formatter(_number())
    ax_q.set(title="Biểu đồ Q–Q so với phân phối chuẩn", xlabel="Phân vị lý thuyết (σ)", ylabel="Phân vị thực tế (σ)")
    for ax in (ax_d, ax_q):
        ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2)
    return fig


def plot_acf(acf: pd.DataFrame, n_obs: int) -> Figure:
    """ACF của r và |r|; acf là kết quả của compute_acf_comparison, n_obs là số lợi suất (để tính vùng 95%)."""
    df = acf[acf["lag"] > 0]
    band = 1.96 / np.sqrt(n_obs)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
    for ax, column, title in zip(axes, ("acf_raw_returns", "acf_abs_returns"),
                                 ("ACF của lợi suất r", "ACF của lợi suất tuyệt đối |r|")):
        ax.axhspan(-band, band, color=GRAY, alpha=0.2, lw=0)
        ax.bar(df["lag"], df[column], width=0.62, color=BLUE)
        ax.axhline(0, color="#C2C2C2", lw=1)
        ax.set(title=title, xlabel="Độ trễ (phiên)")
        ax.xaxis.set_major_formatter(_number())
        ax.yaxis.set_major_formatter(_number(1))
    # Đặt trên cột cao nhất để chữ không đè lên cột nào
    top = max(df["acf_raw_returns"].max(), band)
    axes[0].annotate(f"Vùng xám ±{_vi(band, 3)}: 95% của nhiễu trắng", (df["lag"].max(), top), xytext=(0, 4),
                     textcoords="offset points", ha="right", color=GRAY, fontsize=8.5)
    fig.tight_layout(w_pad=2)
    return fig


def plot_cusum(paths: Dict[str, Tuple[pd.Series, pd.Series]], critical: float) -> Figure:
    """Đường CUSUM của từng thước đo biến động; paths: tên -> (chuẩn hóa HAC, CUSUM thường), critical: ngưỡng 5%."""
    fig, axes = plt.subplots(1, len(paths), figsize=(7.6, 3.0), sharey=True, squeeze=False)
    for ax, (title, (hac, plain)) in zip(axes[0], paths.items()):
        ax.plot(plain, color=ORANGE, lw=1.4, label="CUSUM thường, bỏ qua tự tương quan")
        ax.plot(hac, color=BLUE, lw=2, label="Chuẩn hóa HAC (dùng trong dự án)")
        for level in (-critical, critical):
            ax.axhline(level, color=GRAY, ls="--", lw=1.2)
        ax.set_title(title)
        ax.xaxis.set_major_locator(AutoDateLocator(maxticks=6))
        ax.yaxis.set_major_formatter(_number())
    axes[0, -1].annotate(f"Ngưỡng 5%: ±{_vi(critical, 3)}", (1, critical), xycoords=("axes fraction", "data"), xytext=(0, 3),
                        textcoords="offset points", ha="right", color=GRAY, fontsize=8.5)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    fig.legend(handles[::-1], names[::-1], loc="upper center", ncol=2)
    return fig


CONFIG_NAMES = {   # tên cấu hình HMM ghi trên Hình 18
    "goc": "Gốc: r, σ, H", "goc+ma200": "Gốc + MA200", "goc+ma200_xep_theo_xu_huong": "Gốc + MA200, xếp theo xu hướng",
    "ma200+vol": "MA200 + σ", "ma200+doc": "MA200 + độ dốc", "ma200+doc+vol": "MA200 + độ dốc + σ",
    "ma200+momentum+vol": "MA200 + momentum + σ"
}


def plot_config_comparison(selection: pd.DataFrame, period: str, n_seeds: int) -> Figure:
    """Balanced accuracy của các cấu hình HMM (cam: được chọn); selection là bảng của select_hmm_config."""
    df = selection.sort_values("Bal Accuracy", ascending=False).reset_index(drop=True)
    ma200 = float((df["Bal Accuracy"] - df["Diff vs MA200"]).iloc[0])
    fig, ax = plt.subplots(figsize=(7.6, 0.9 + 0.34 * len(df)))
    ax.hlines(df.index, df["Seed Min"], df["Seed Max"], color="#9CC6F5", lw=6, zorder=2)
    ax.scatter(df["Bal Accuracy"], df.index, s=60, color=np.where(df["Selected"], ORANGE, BLUE), edgecolor="white", lw=1, zorder=4)
    for row, (score, right) in enumerate(zip(df["Bal Accuracy"], df["Seed Max"])):
        ax.annotate(_vi(score, 3), (right, row), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.5, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    last = len(df) - 1
    ax.axvline(1 / 3, color=GRAY, ls=":", lw=1.4)
    ax.axvline(ma200, color=GRAY, ls="--", lw=1.4)
    ax.annotate(f"Đoán bừa: {_vi(1 / 3, 3)}", (1 / 3, 0), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                color=GRAY, fontsize=8.5)
    ax.annotate(f"Quy tắc MA200: {_vi(ma200, 3)}", (ma200, last), xytext=(4, 0), textcoords="offset points", va="center",
                color=GRAY, fontsize=8.5)
    ax.set_yticks(df.index, [CONFIG_NAMES.get(name, name) for name in df["Config"]])
    ax.set_ylim(last + 0.5, -0.5)
    ax.set_xlim(min(df["Seed Min"].min(), 1 / 3) - 0.08, max(df["Seed Max"].max(), ma200) + 0.08)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(_number(1))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Balanced accuracy walk-forward {period} (chấm: trung bình {n_seeds} seed, thanh: thấp nhất đến cao nhất)")
    return fig


WALK_FORWARD_MODELS = {"HMM lọc": "pred_hmm_filtered", "Quy tắc MA200": "pred_ma200", "Nhãn phổ biến nhất": "pred_majority"}


def plot_confusion_matrices(predictions: pd.DataFrame) -> Figure:
    """Ma trận nhầm lẫn walk-forward của HMM và hai mốc so sánh; màu và % tính trong từng nhãn tham chiếu."""
    states = ["Bear", "Sideways", "Bull"]
    cmap = LinearSegmentedColormap.from_list("share", ["#F4F9FE", "#9CC6F5", BLUE, "#0B3A7A"])
    fig, axes = plt.subplots(1, len(WALK_FORWARD_MODELS), figsize=(7.6, 2.9), sharey=True)
    for ax, (title, column) in zip(axes, WALK_FORWARD_MODELS.items()):
        counts = pd.crosstab(predictions["teacher_label"], predictions[column]).reindex(
            index=range(3), columns=range(3), fill_value=0).to_numpy()
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.pcolormesh(np.arange(4) - 0.5, np.arange(4) - 0.5, share, cmap=cmap, vmin=0, vmax=1, edgecolor="white", lw=2)
        for (i, j), count in np.ndenumerate(counts):
            ax.text(j, i, f"{count}\n{_vi(100 * share[i, j])}%", ha="center", va="center", fontsize=8.5,
                    color="white" if share[i, j] > 0.55 else "black")
        ax.set(title=title, xlabel="Dự đoán", aspect="equal")
        ax.set_xticks(range(3), states)
        ax.set_yticks(range(3), states)
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylim(2.5, -0.5)
    axes[0].set_ylabel("Nhãn tham chiếu")
    fig.tight_layout(w_pad=1)
    return fig


def plot_accuracy_by_year(summary: pd.DataFrame) -> Figure:
    """Accuracy từng năm của HMM và hai mốc so sánh, kèm các nhãn có trong năm; summary là regime_walkforward.parquet."""
    models = {"Filtered_HMM_3State": ("HMM lọc", BLUE), "Baseline_MA200_Slope": ("Quy tắc MA200", ORANGE),
              "Baseline_Majority_Class": ("Nhãn phổ biến nhất", GREEN)}
    years = summary[summary["Period"].str.isdigit()]
    accuracy = years.pivot(index="Period", columns="Model", values="Accuracy").sort_index()
    counts = years.drop_duplicates("Period").set_index("Period")[["True Bear", "True Sideways", "True Bull"]]
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    for i, (model, (name, color)) in enumerate(models.items()):
        x = np.arange(len(accuracy)) + (i - 1) * 0.27
        ax.bar(x, accuracy[model], width=0.24, color=color, label=name)
        for position, value in zip(x, accuracy[model]):
            ax.annotate(_vi(100 * value), (position, value), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    # Dưới mỗi năm là các nhãn tham chiếu có trong năm, nhiều phiên nhất đứng trước
    present = [", ".join(c.removeprefix("True ") for c, n in counts.loc[year].sort_values(ascending=False).items() if n > 0)
               for year in accuracy.index]
    ax.set_xticks(range(len(accuracy)), [f"{year}\n{states}" for year, states in zip(accuracy.index, present)], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(_percent())
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Accuracy")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1))
    return fig

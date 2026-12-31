"""
Streamlit Mini-Dashboard cho Dự án Dow Jones 30 EDA, Fractal Analysis & Regime Detection.
Chạy từ thư mục gốc dự án: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

# Thêm thư mục gốc dự án vào PYTHONPATH
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from src.config import SETTINGS
from src.fractal import rs_hurst, dfa_hurst, mfdfa, shuffle_series, phase_randomized_surrogate
from src.breaks import CUSUM_CRITICAL_5PCT, cusum_path, detect_pelt_breaks
from src.eda import compute_acf_comparison, compute_volume_profile, compute_intraday_u_shape, last_n_sessions
from src.bars import prepare_adjusted_intraday
from src.io import read_parquet_optimized, get_symbol_daily, default_symbol
from src.provenance import SOURCE_FILE, read_data_source
from src.regimes import lunde_timmermann_labels



# CẤU HÌNH TRANG STREAMLIT

st.set_page_config(
    page_title="Dow Jones 30 Quant Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)



# HÀM LOAD DỮ LIỆU CACHED (ST.CACHE_DATA)

def processed_signature() -> tuple:
    """Dấu vết thời gian của data/processed: đổi khi pipeline chạy lại, để cache tự làm mới."""
    p_dir = SETTINGS.PROCESSED_DATA_DIR
    paths = [*p_dir.glob("*.parquet"), p_dir / SOURCE_FILE]
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in paths if p.exists()))


@st.cache_data
def load_processed_data(signature: tuple):
    """Load toàn bộ dữ liệu parquet đã xử lý sẵn từ data/processed/."""
    p_dir = SETTINGS.PROCESSED_DATA_DIR

    data = {}

    # 1. Daily Clean
    if (p_dir / "daily_clean.parquet").exists():
        data["daily"] = read_parquet_optimized(p_dir / "daily_clean.parquet", downcast_float32=False)

    # 2. Intraday 1-min Clean
    if (p_dir / "intraday_1m_clean.parquet").exists():
        data["intraday_1m"] = read_parquet_optimized(p_dir / "intraday_1m_clean.parquet", downcast_float32=False)

    # 3. Dollar Bars
    if (p_dir / "dollar_bars.parquet").exists():
        data["dollar_bars"] = pd.read_parquet(p_dir / "dollar_bars.parquet")

    if (p_dir / "bars_kurtosis.parquet").exists():
        data["bars_kurtosis"] = pd.read_parquet(p_dir / "bars_kurtosis.parquet")

    # 4. Rolling Hurst
    if (p_dir / "rolling_hurst.parquet").exists():
        data["rolling_hurst"] = pd.read_parquet(p_dir / "rolling_hurst.parquet")

    if (p_dir / "fractal_summary.parquet").exists():
        data["fractal_summary"] = pd.read_parquet(p_dir / "fractal_summary.parquet")
    if (p_dir / "structural_break_tests.parquet").exists():
        data["break_tests"] = pd.read_parquet(p_dir / "structural_break_tests.parquet")
    if (p_dir / "intraday_volume_quality.parquet").exists():
        data["volume_quality"] = pd.read_parquet(p_dir / "intraday_volume_quality.parquet")

    # 5. Structural Breaks
    if (p_dir / "structural_breaks.parquet").exists():
        data["breaks"] = pd.read_parquet(p_dir / "structural_breaks.parquet")

    # 6. Volatility Estimates & Benchmark
    if (p_dir / "volatility_estimates.parquet").exists():
        data["vol_estimates"] = pd.read_parquet(p_dir / "volatility_estimates.parquet")
    if (p_dir / "volatility_benchmark.parquet").exists():
        data["vol_benchmark"] = pd.read_parquet(p_dir / "volatility_benchmark.parquet")

    # 7. Regime Predictions & Summary
    if (p_dir / "regime_predictions.parquet").exists():
        data["regimes"] = pd.read_parquet(p_dir / "regime_predictions.parquet")
    if (p_dir / "regime_summary.parquet").exists():
        data["regime_summary"] = pd.read_parquet(p_dir / "regime_summary.parquet")

    if (p_dir / "regime_evaluation.parquet").exists():
        data["regime_evaluation"] = pd.read_parquet(p_dir / "regime_evaluation.parquet")
    if (p_dir / "regime_walkforward.parquet").exists():
        data["regime_walkforward"] = pd.read_parquet(p_dir / "regime_walkforward.parquet")
    if (p_dir / "regime_walkforward_predictions.parquet").exists():
        data["regime_walkforward_pred"] = pd.read_parquet(p_dir / "regime_walkforward_predictions.parquet")
    if (p_dir / "regime_model_selection.parquet").exists():
        data["regime_selection"] = pd.read_parquet(p_dir / "regime_model_selection.parquet")
    if (p_dir / "regime_heatmap.parquet").exists():
        data["regime_heatmap"] = pd.read_parquet(p_dir / "regime_heatmap.parquet")

    return data


# MÀU VÀ TÊN DÙNG CHUNG CHO CÁC BIỂU ĐỒ

REGIME_NAMES = ["Bear", "Sideways", "Bull"]
REGIME_COLORS = {0: "#EF5350", 1: "#FFA726", 2: "#66BB6A"}
MAIN_COLOR, SECOND_COLOR, THIRD_COLOR = "#257DE0", "#F47230", "#00B894"
WALK_FORWARD_MODELS = {
    "Filtered_HMM_3State": ("HMM lọc", MAIN_COLOR),
    "Baseline_MA200_Slope": ("Quy tắc MA200", SECOND_COLOR),
    "Baseline_Majority_Class": ("Nhãn phổ biến nhất", THIRD_COLOR)
}
TOP_LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)


# BIỂU ĐỒ BỔ SUNG TỪ BÁO CÁO

def fig_price_with_reference_regime(close: pd.Series) -> go.Figure:
    """Giá toàn giai đoạn, nền tô theo nhãn tham chiếu Lunde-Timmermann (Bull để nền trống)."""
    labels = lunde_timmermann_labels(close, trend_threshold=0.20)
    fig = go.Figure(go.Scatter(x=close.index, y=close, mode="lines", name="DJI đóng cửa", line=dict(color=MAIN_COLOR, width=1.5)))
    for _, segment in labels.groupby((labels != labels.shift()).cumsum()):
        code = int(segment.iloc[0])
        if code != 2:
            end = min(close.index.get_loc(segment.index[-1]) + 1, len(close) - 1)
            fig.add_vrect(x0=segment.index[0], x1=close.index[end], fillcolor=REGIME_COLORS[code],
                          opacity=0.22, line_width=0, layer="below")
    for code in (0, 1):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=REGIME_NAMES[code],
                                 marker=dict(symbol="square", size=12, color=REGIME_COLORS[code], opacity=0.5)))
    fig.update_yaxes(type="log", title_text="Điểm số (thang log)", tickvals=[15000, 20000, 30000, 40000, 50000], tickformat=",")
    fig.update_layout(legend=TOP_LEGEND)
    return fig


def fig_accuracy_by_year(walk_forward: pd.DataFrame) -> go.Figure:
    """Accuracy walk-forward của HMM và hai baseline theo từng năm."""
    yearly = walk_forward[walk_forward["Period"] != "Tất cả"]
    fig = go.Figure()
    for model, (name, color) in WALK_FORWARD_MODELS.items():
        rows = yearly[yearly["Model"] == model]
        present = [", ".join(n for n in REGIME_NAMES[::-1] if row[f"True {n}"] > 0) for _, row in rows.iterrows()]
        fig.add_trace(go.Bar(
            x=[f"{year}<br>{states}" for year, states in zip(rows["Period"], present)], y=rows["Accuracy"],
            name=name, marker_color=color, text=rows["Accuracy"], texttemplate="%{text:.0%}", textposition="outside"
        ))
    fig.update_yaxes(tickformat=".0%", range=[0, 1.1], title_text="Accuracy")
    fig.update_layout(title="Accuracy theo năm (dòng dưới: các nhãn có thật trong năm)", barmode="group", legend=TOP_LEGEND, margin_t=100)
    return fig


def fig_confusion(predictions: pd.DataFrame) -> go.Figure:
    """Ma trận nhầm lẫn walk-forward của HMM và MA200, tô màu theo tỷ lệ trong từng nhãn tham chiếu."""
    models = {"HMM lọc": "pred_hmm_filtered", "Quy tắc MA200": "pred_ma200"}
    fig = make_subplots(rows=1, cols=2, subplot_titles=list(models), shared_yaxes=True, horizontal_spacing=0.06)
    for col, column in enumerate(models.values(), start=1):
        counts = pd.crosstab(predictions["teacher_label"], predictions[column]).reindex(
            index=range(3), columns=range(3), fill_value=0).to_numpy()
        totals = counts.sum(axis=1, keepdims=True)
        share = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)
        text = [[f"{n}<br>{p:.0%}" for n, p in zip(*row)] for row in zip(counts, share)]
        fig.add_trace(go.Heatmap(
            z=share, x=REGIME_NAMES, y=REGIME_NAMES, text=text, texttemplate="%{text}", zmin=0, zmax=1, xgap=2, ygap=2,
            colorscale="Blues", showscale=False, hovertemplate="Tham chiếu %{y}, dự đoán %{x}: %{text}<extra></extra>"
        ), row=1, col=col)
    fig.update_xaxes(title_text="Dự đoán")
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(title_text="Nhãn tham chiếu", col=1)
    fig.update_layout(title="Ma trận nhầm lẫn, gộp mọi năm (% theo hàng)")
    return fig


def fig_config_comparison(selection: pd.DataFrame) -> go.Figure:
    """Balanced accuracy của các cấu hình HMM: trung bình và khoảng dao động qua các seed."""
    df = selection.iloc[::-1]
    score, ma200 = df["Bal Accuracy"], float((df["Bal Accuracy"] - df["Diff vs MA200"]).iloc[0])
    fig = go.Figure(go.Scatter(
        x=score, y=df["Config"], mode="markers", name="Trung bình các seed",
        marker=dict(size=11, color=[SECOND_COLOR if chosen else MAIN_COLOR for chosen in df["Selected"]]),
        error_x=dict(type="data", symmetric=False, array=df["Seed Max"] - score, arrayminus=score - df["Seed Min"],
                     color="#9CC6F5", thickness=4, width=0),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"
    ))
    fig.add_vline(x=ma200, line_dash="dash", line_color="gray", annotation_text=f"MA200: {ma200:.3f}")
    fig.add_vline(x=1 / 3, line_dash="dot", line_color="gray", annotation_text="Đoán bừa: 0.333", annotation_position="top left")
    fig.update_layout(title="Balanced accuracy của các cấu hình (cam: được chọn; thanh: seed thấp nhất đến cao nhất)",
                      xaxis_title="Balanced accuracy", margin_t=90)
    return fig


def fig_return_distribution(returns: pd.Series) -> go.Figure:
    """Mật độ lợi suất so với phân phối chuẩn, và biểu đồ Q-Q."""
    mean, std = returns.mean(), returns.std()
    z = np.sort((returns - mean) / std)
    normal_q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    limit = float(returns.abs().max()) * 1.05
    grid = np.linspace(-limit, limit, 400)
    pdf = stats.norm.pdf(grid, mean, std)
    density, edges = np.histogram(returns, bins=100, range=(-limit, limit), density=True)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Mật độ lợi suất ngày (thang log)", "Biểu đồ Q-Q so với phân phối chuẩn"))
    fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=density, name="Thực tế", marker_color=MAIN_COLOR), row=1, col=1)
    fig.add_trace(go.Scatter(x=grid, y=pdf, name="Chuẩn cùng độ lệch chuẩn", line=dict(color=SECOND_COLOR)), row=1, col=1)
    fig.add_trace(go.Scatter(x=normal_q, y=z, mode="markers", name="Phân vị thực tế", showlegend=False, marker=dict(size=4, color=MAIN_COLOR)), row=1, col=2)
    fig.add_trace(go.Scatter(x=[-4, 4], y=[-4, 4], mode="lines", name="Nếu là phân phối chuẩn", line=dict(color="gray", dash="dash")), row=1, col=2)
    lowest = density[density > 0].min()
    fig.update_yaxes(type="log", range=[np.log10(lowest / 2), np.log10(density.max() * 2)], dtick=1, row=1, col=1)
    fig.update_xaxes(tickformat=".0%", title_text="Lợi suất ngày", row=1, col=1)
    fig.update_xaxes(title_text="Phân vị lý thuyết (σ)", row=1, col=2)
    fig.update_yaxes(title_text="Phân vị thực tế (σ)", row=1, col=2)
    fig.update_layout(bargap=0, legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="right", x=1), margin_t=100)
    return fig


def fig_acf(returns: pd.Series, max_lag: int = 40) -> go.Figure:
    """ACF của lợi suất và của lợi suất tuyệt đối, kèm vùng 95% của nhiễu trắng."""
    acf = compute_acf_comparison(returns, max_lag=max_lag).iloc[1:]
    band = 1.96 / np.sqrt(len(returns))
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Lợi suất r", "Lợi suất tuyệt đối |r|"))
    for col, column in enumerate(["acf_raw_returns", "acf_abs_returns"], start=1):
        fig.add_trace(go.Bar(x=acf["lag"], y=acf[column], marker_color=MAIN_COLOR, showlegend=False), row=1, col=col)
        fig.add_hrect(y0=-band, y1=band, fillcolor="gray", opacity=0.2, line_width=0, row=1, col=col)
    fig.update_xaxes(title_text="Độ trễ (phiên)")
    fig.update_yaxes(title_text="Tự tương quan", col=1)
    return fig


def fig_cusum(paths: dict) -> go.Figure:
    """Đường CUSUM đã chuẩn hóa HAC của từng thước đo biến động, kèm ngưỡng 5%."""
    fig = go.Figure()
    for (name, path), color in zip(paths.items(), (MAIN_COLOR, SECOND_COLOR)):
        fig.add_trace(go.Scatter(x=path.index, y=path, mode="lines", name=name, line=dict(color=color)))
    fig.add_hline(y=CUSUM_CRITICAL_5PCT, line_dash="dash", line_color="gray", annotation_text=f"Ngưỡng 5%: ±{CUSUM_CRITICAL_5PCT:.3f}")
    fig.add_hline(y=-CUSUM_CRITICAL_5PCT, line_dash="dash", line_color="gray")
    fig.update_layout(title="Đường CUSUM chuẩn hóa HAC", yaxis_title="CUSUM", legend=TOP_LEGEND)
    return fig


def fig_volume_quality(quality: pd.DataFrame) -> go.Figure:
    """Số phiên có khối lượng 1 phút bị lỗi theo mã; màu cho biết mã được giữ hay bị loại."""
    df = quality.sort_values(["bad_sessions", "symbol"])
    fig = go.Figure()
    for reliable, name, color in ((True, "Đáng tin", MAIN_COLOR), (False, "Bị loại", SECOND_COLOR)):
        rows = df[df["reliable"] == reliable]
        fig.add_trace(go.Bar(x=rows["symbol"], y=rows["bad_sessions"], name=f"{name} ({len(rows)} mã)", marker_color=color))
    fig.update_layout(yaxis_title="Số phiên có khối lượng lỗi", legend=TOP_LEGEND)
    fig.update_xaxes(categoryorder="array", categoryarray=df["symbol"].tolist())
    return fig


def fig_bars_kurtosis(kurtosis: pd.DataFrame) -> go.Figure:
    """Excess kurtosis của time bars và dollar bars cùng tần suất, theo mã."""
    df = kurtosis.dropna().copy()
    df = df.iloc[(df["kurtosis_dollar_bars"].abs() - df["kurtosis_time_bars"].abs()).argsort()[::-1]]
    fig = go.Figure()
    for row in df.itertuples():
        fig.add_shape(type="line", x0=row.kurtosis_time_bars, x1=row.kurtosis_dollar_bars, y0=row.symbol, y1=row.symbol,
                      line=dict(color="lightgray", width=3), layer="below")
    for column, name, color in (("kurtosis_time_bars", "Time bars cùng tần suất", SECOND_COLOR),
                                ("kurtosis_dollar_bars", "Dollar bars", MAIN_COLOR)):
        fig.add_trace(go.Scatter(x=df[column], y=df["symbol"], mode="markers", name=name, marker=dict(size=11, color=color)))
    fig.update_layout(xaxis_title="Excess kurtosis (phân phối chuẩn = 0)", legend=TOP_LEGEND, height=max(350, 26 * len(df) + 120))
    fig.update_yaxes(type="category", dtick=1)
    return fig


# Load dữ liệu
DATA = load_processed_data(processed_signature())
SOURCE = read_data_source(SETTINGS.PROCESSED_DATA_DIR)

if SOURCE is None:
    st.error("⚠️ Không rõ nguồn gốc dữ liệu trong `data/processed`. Hãy chạy lại `python run_stage1.py`.")
elif SOURCE["is_mock"]:
    st.error("⚠️ **DỮ LIỆU GIẢ LẬP**: mọi con số trên dashboard được tính từ dữ liệu ngẫu nhiên, không phải giá Dow Jones 30 thật.")



# SIDEBAR NAVIGATION

st.sidebar.title("📊 Dow Jones 30 Quantitative Dashboard")
st.sidebar.markdown("**Dự án EDA, Fractal & Regime Analysis**")

menu = st.sidebar.radio(
    "Chọn Module Khảo Sát:",
    [
        "1. Overview & Regime Heatmap",
        "2. Hurst & Fractal Analysis",
        "3. Structural Breaks Detection",
        "4. Volatility Estimators & Benchmark",
        "5. Intraday & Volume Profile"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Hệ thống chạy trên nền Cache**: Mọi dữ liệu đã tính toán trước được lưu trữ Parquet tối ưu truy xuất.")



# TRANG 1: OVERVIEW & REGIME HEATMAP

if menu.startswith("1"):
    st.title("📈 Trang 1: Tổng Quan Dow Jones Index & Phân Loại Regime")
    st.markdown("Khảo sát chuỗi giá trong giai đoạn hold-out, nhận diện trạng thái thị trường nhân quả bằng mô hình **Causal Filtered Gaussian HMM** và thống kê đặc tính Lợi suất / Volatility.")

    if "regimes" in DATA and not DATA["regimes"].empty:
        df_reg = DATA["regimes"].copy()
        st.caption(f"Giai đoạn hold-out: {df_reg.index.min():%d/%m/%Y} - {df_reg.index.max():%d/%m/%Y} ({len(df_reg)} phiên)")

        # KPI Metrics Top
        col1, col2, col3, col4 = st.columns(4)
        last_price = df_reg["close"].iloc[-1]
        # Ghép lợi suất từng phiên để tính cả phiên đầu tiên (so với giá đóng cửa trước hold-out)
        ret_period = ((1 + df_reg["return"]).prod() - 1) * 100
        vol_mean = df_reg["volatility"].mean() * 100
        curr_regime = {0: "🐻 Bear", 1: "🦀 Sideways", 2: "🐂 Bull"}.get(df_reg["pred_hmm_filtered"].iloc[-1], "N/A")

        col1.metric("Dow Jones Cuối Giai Đoạn", f"{last_price:,.2f}")
        col2.metric("Lợi Suất Giai Đoạn Hold-out", f"{ret_period:+.2f}%")
        col3.metric("Biến Động TB (Annualized)", f"{vol_mean:.2f}%")
        col4.metric("Trạng Thái Cuối Giai Đoạn", curr_regime)

        st.markdown("---")

        # 1. Toàn bộ chuỗi giá và nhãn tham chiếu
        if "daily" in DATA and not DATA["daily"].empty:
            st.subheader("1. Chuỗi Giá Toàn Giai Đoạn Và Regime Tham Chiếu (Lunde-Timmermann)")
            index_close = get_symbol_daily(DATA["daily"], default_symbol(DATA["daily"]))["close"]
            st.plotly_chart(fig_price_with_reference_regime(index_close), width="stretch")
            st.caption("Nền trống là Bull. Nhãn tham chiếu được gán sau khi đã biết cả chuỗi giá, nên chỉ dùng để đánh giá mô hình.")

        # 2. Biểu đồ Chuỗi Giá Tô Màu Theo Regime
        st.subheader("2. Chuỗi Giá Dow Jones Tô Màu Theo Trạng Thái Regime (Filtered HMM)")
        fig_price = go.Figure()

        colors = {0: "#EF5350", 1: "#FFA726", 2: "#66BB6A"}  # 0: Bear (Đỏ), 1: Sideways (Cam), 2: Bull (Xanh)
        regime_labels = {0: "Bear Market", 1: "Sideways Market", 2: "Bull Market"}

        for state_code in [0, 1, 2]:
            state_df = df_reg[df_reg["pred_hmm_filtered"] == state_code]
            fig_price.add_trace(go.Scatter(
                x=state_df.index,
                y=state_df["close"],
                mode="markers",
                marker=dict(color=colors[state_code], size=4),
                name=regime_labels[state_code]
            ))

        fig_price.add_trace(go.Scatter(
            x=df_reg.index, y=df_reg["close"], mode="lines",
            line=dict(color="gray", width=1), opacity=0.5, name="DJI Price Line"
        ))

        fig_price.update_layout(
            title="Dow Jones Index Price Chart Color-coded by Filtered HMM Regime",
            xaxis_title="Ngày", yaxis_title="Điểm Số Dow Jones",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_price, width="stretch")

        # 3. Heatmap & Probability Stacked
        st.subheader("3. Diễn Biến Xác Suất Trạng Thái (Filtered Probabilities)")
        fig_prob = go.Figure()
        fig_prob.add_trace(go.Scatter(x=df_reg.index, y=df_reg["prob_bull"], name="Prob Bull", stackgroup='one', fillcolor='rgba(102,187,106,0.5)', line=dict(width=0)))
        fig_prob.add_trace(go.Scatter(x=df_reg.index, y=df_reg["prob_sideways"], name="Prob Sideways", stackgroup='one', fillcolor='rgba(255,167,38,0.5)', line=dict(width=0)))
        fig_prob.add_trace(go.Scatter(x=df_reg.index, y=df_reg["prob_bear"], name="Prob Bear", stackgroup='one', fillcolor='rgba(239,83,80,0.5)', line=dict(width=0)))

        fig_prob.update_layout(title="Xác Suất Lọc (Filtered Probability) P(State | X_t) Nhân Quả", yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig_prob, width="stretch")

        # 4. Bảng thống kê theo regime
        st.subheader("4. Bảng Thống Kê Đặc Tính Lợi Suất & Volatility Theo Regime")
        if "regime_summary" in DATA and not DATA["regime_summary"].empty:
            st.dataframe(DATA["regime_summary"].style.format({
                "percentage_of_time": "{:.2f}%",
                "annualized_return": "{:+.4f}",
                "annualized_volatility": "{:.4f}",
                "skewness": "{:.4f}"
            }), width="stretch")
        else:
            st.info("Đang cập nhật bảng tổng hợp regime_summary...")
        st.caption(
            "Lợi suất mỗi phiên được gán cho regime HMM đã biết ở cuối phiên trước. Đây là thống kê mô tả của một năm; "
            "dòng có too_few_days = True có quá ít phiên để đọc số quy năm."
        )

        # 5. Đánh giá trên hold-out
        if "regime_evaluation" in DATA:
            st.subheader("5. Đánh Giá Mô Hình Trên Hold-out")
            df_eval = DATA["regime_evaluation"]
            st.dataframe(df_eval, width="stretch", hide_index=True)
            if "Single Class" in df_eval and df_eval["Single Class"].any():
                st.warning("Hold-out chỉ có một lớp nhãn teacher nên không đánh giá được khả năng phân loại: "
                           "Majority/Persistence đạt 100% một cách hiển nhiên. Hãy xem kết quả walk-forward ở mục 6.")
            st.caption("Baseline_Persistence_ExPost dùng nhãn teacher của hôm qua (nhìn tương lai), chỉ là mốc so sánh. "
                       "Acc Seed Min/Max: khoảng độ chính xác khi đổi điểm khởi tạo của HMM; dự đoán HMM dùng xác suất trung bình của mọi seed.")

        # 6. Đánh giá cuốn chiếu
        if "regime_walkforward" in DATA:
            st.subheader("6. Đánh Giá Cuốn Chiếu (Walk-forward) Trên Các Năm Trước 2025")
            st.dataframe(DATA["regime_walkforward"], width="stretch", hide_index=True)
            st.caption("Mỗi năm được dự đoán bằng mô hình chỉ học từ các năm trước đó. Tách riêng với hold-out 2025.")
            col_year, col_confusion = st.columns(2)
            col_year.plotly_chart(fig_accuracy_by_year(DATA["regime_walkforward"]), width="stretch")
            if "regime_walkforward_pred" in DATA:
                col_confusion.plotly_chart(fig_confusion(DATA["regime_walkforward_pred"]), width="stretch")
            else:
                col_confusion.info("Chưa có ma trận nhầm lẫn: hãy chạy lại `python run_stage6.py`.")
            if "regime_selection" in DATA:
                st.markdown("**Các cấu hình HMM đã so sánh** (chọn theo balanced accuracy)")
                st.plotly_chart(fig_config_comparison(DATA["regime_selection"]), width="stretch")
                st.dataframe(DATA["regime_selection"], width="stretch", hide_index=True)
                st.caption(
                    "Bal Accuracy là trung bình qua các seed khởi tạo, Seed Min/Max là khoảng dao động. "
                    "Diff vs MA200 là chênh lệch so với quy tắc MA200; nếu CI chứa 0 thì chưa đủ bằng chứng HMM tốt hơn. "
                    "Unstable Fits là số lần huấn luyện có log-likelihood giảm ở vòng cuối, Unstable Selected là số mô hình được giữ lại thuộc nhóm đó. "
                    "Điểm của cấu hình được chọn bị lạc quan, vì nó được chọn trên chính các năm này."
                )

        # 7. Heatmap mã x tháng
        if "regime_heatmap" in DATA and not DATA["regime_heatmap"].empty:
            st.subheader("7. Regime Heatmap Theo Mã Và Tháng (Quy tắc MA200 + Slope)")
            df_heat = DATA["regime_heatmap"]
            fig_heat = go.Figure(go.Heatmap(
                z=df_heat.to_numpy(dtype=float), x=list(df_heat.columns), y=list(df_heat.index),
                zmin=0, zmax=2, xgap=1, ygap=1,
                colorscale=[[0, "#EF5350"], [1 / 3, "#EF5350"], [1 / 3, "#FFA726"],
                            [2 / 3, "#FFA726"], [2 / 3, "#66BB6A"], [1, "#66BB6A"]],
                colorbar=dict(tickvals=[1 / 3, 1, 5 / 3], ticktext=["Bear", "Sideways", "Bull"])
            ))
            fig_heat.update_layout(xaxis_title="Tháng", yaxis_title="Mã")
            fig_heat.update_xaxes(type="category")
            st.plotly_chart(fig_heat, width="stretch")

    else:
        st.warning("⚠️ Không tìm thấy dữ liệu `regime_predictions.parquet`. Vui lòng chạy `python run_stage6.py` trước!")


# TRANG 2: HURST & FRACTAL ANALYSIS

elif menu.startswith("2"):
    st.title("🌀 Trang 2: Phân Tích Fractal & Hurst Exponent")
    st.markdown("Khảo sát thuộc tính Long Memory, đa fractal (Multifractal) và bóc tách nguồn gốc đa fractal bằng kỹ thuật **Surrogate Analysis**.")

    if "daily" in DATA and not DATA["daily"].empty:
        df_daily = DATA["daily"].copy()
        sub = get_symbol_daily(df_daily, default_symbol(df_daily))
        returns = sub["close"].pct_change().dropna().to_numpy()

        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 R/S & DFA Linear Analysis", "🔬 MFDFA Phổ Đa Fractal", "📈 Rolling Hurst Timeline", "📉 Phân Phối & Tự Tương Quan"
        ])

        with tab1:
            st.subheader("1. So Sánh R/S Analysis vs Detrended Fluctuation Analysis (DFA)")
            col_a, col_b = st.columns(2)

            with col_a:
                h_rs, rs_det = rs_hurst(returns, anis_lloyd_correct=True)
                st.metric("Hurst Exponent (R/S Anis-Lloyd)", f"{h_rs:.4f}")
                fig_rs = px.line(x=np.log(rs_det["scales"]), y=np.log(rs_det["rs_values"]), labels={'x': 'log(scale)', 'y': 'log(R/S)'}, title="Log-Log Plot: R/S Analysis")
                st.plotly_chart(fig_rs, width="stretch")

            with col_b:
                h_dfa, dfa_det = dfa_hurst(returns, order=1)
                st.metric("Hurst Exponent (DFA-1)", f"{h_dfa:.4f}")
                fig_dfa = px.line(x=np.log(dfa_det["scales"]), y=np.log(dfa_det["fluctuations"]), labels={'x': 'log(scale)', 'y': 'log(F(n))'}, title="Log-Log Plot: DFA-1")
                st.plotly_chart(fig_dfa, width="stretch")

            if "fractal_summary" in DATA and "dfa_null_low" in DATA["fractal_summary"]:
                row = DATA["fractal_summary"].iloc[0]
                inside = row["dfa_null_low"] <= h_dfa <= row["dfa_null_high"]
                st.info(
                    f"Nếu lợi suất không có trí nhớ, DFA vẫn dao động trong khoảng {row['dfa_null_low']:.3f} - "
                    f"{row['dfa_null_high']:.3f} (95%). Giá trị {h_dfa:.3f} "
                    + ("nằm trong khoảng này, nên chưa khác 0.5 rõ ràng." if inside else "nằm ngoài khoảng này.")
                )

        with tab2:
            st.subheader("2. MFDFA - Bóc Tách Nguồn Gốc Đa Fractal (Surrogate Analysis)")
            st.markdown("So sánh phổ Singularity $f(\\alpha)$ giữa **Gốc**, **Shuffled** (Xóa tương quan thời gian $\\rightarrow$ Fat Tails), và **Phase Surrogate** (Xóa phi tuyến $\\rightarrow$ Linear Correlation).")

            with st.spinner("Đang tính toán MFDFA..."):
                mf_orig = mfdfa(returns)
                # Giai đoạn 3 lưu seed của lần chạy có Δα trung vị; thiếu thì chỉ có một lần chạy với seed 42
                has_median = "fractal_summary" in DATA and "mfdfa_shuffled_seed" in DATA["fractal_summary"]
                row = DATA["fractal_summary"].iloc[0] if has_median else {}
                mf_shuf = mfdfa(shuffle_series(returns, seed=int(row.get("mfdfa_shuffled_seed", 42))))
                mf_surr = mfdfa(phase_randomized_surrogate(returns, seed=int(row.get("mfdfa_surrogate_seed", 42))))

            fig_mf = go.Figure()
            fig_mf.add_trace(go.Scatter(x=mf_orig["alpha"], y=mf_orig["f_alpha"], mode="lines+markers", name=f"Original (Δα={mf_orig['delta_alpha']:.3f})"))
            fig_mf.add_trace(go.Scatter(x=mf_shuf["alpha"], y=mf_shuf["f_alpha"], mode="lines+markers", name=f"Shuffled - Fat Tails (Δα={mf_shuf['delta_alpha']:.3f})"))
            fig_mf.add_trace(go.Scatter(x=mf_surr["alpha"], y=mf_surr["f_alpha"], mode="lines+markers", name=f"Phase Surrogate - Linear Correlation (Δα={mf_surr['delta_alpha']:.3f})"))

            fig_mf.update_layout(title="Singularity Spectrum f(α) Comparison", xaxis_title="Singularity Exponent α", yaxis_title="Multifractal Spectrum f(α)")
            st.plotly_chart(fig_mf, width="stretch")
            if has_median:
                st.caption(f"Shuffled và Phase Surrogate: lần chạy có Δα trung vị trong {int(row['mfdfa_n_surrogates'])} lần mỗi loại.")
            else:
                st.caption("Shuffled và Phase Surrogate chỉ là một lần chạy, Δα dao động mạnh theo seed. "
                           "Chạy `python run_stage3.py` để dùng trung vị.")

        with tab3:
            st.subheader("3. Rolling Hurst Exponent Timeline (Cửa sổ trượt 250 phiên)")
            if "rolling_hurst" in DATA and not DATA["rolling_hurst"].empty:
                df_rh = DATA["rolling_hurst"].copy()
                fig_rh = px.line(df_rh, y="hurst", title="Rolling Hurst Exponent H_t (Window = 250 days)")
                fig_rh.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Random Walk (H=0.5)")
                if "fractal_summary" in DATA and "rolling_null_low" in DATA["fractal_summary"]:
                    row = DATA["fractal_summary"].iloc[0]
                    fig_rh.add_hrect(y0=row["rolling_null_low"], y1=row["rolling_null_high"], fillcolor="gray", opacity=0.15, line_width=0)
                st.plotly_chart(fig_rh, width="stretch")
                st.caption("Vùng xám: 95% giá trị khi lợi suất không có trí nhớ. Dao động bên trong vùng này là nhiễu ước lượng.")
            else:
                st.info("Vui lòng chạy `python run_stage3.py` để sinh dữ liệu Rolling Hurst.")

        with tab4:
            daily_returns = sub["close"].pct_change().dropna()
            st.subheader("4. Phân Phối Lợi Suất Ngày")
            st.plotly_chart(fig_return_distribution(daily_returns), width="stretch")
            st.caption(f"Excess kurtosis {stats.kurtosis(daily_returns):.2f}, skewness {stats.skew(daily_returns):.2f} "
                       f"({len(daily_returns):,} phiên). Phân phối chuẩn có cả hai bằng 0.")
            st.subheader("5. Tự Tương Quan (ACF)")
            st.plotly_chart(fig_acf(daily_returns), width="stretch")
            st.caption("Vùng xám: 95% giá trị của nhiễu trắng. Cột của |r| nằm cao và giảm chậm nghĩa là biến động đi theo cụm.")

    else:
        st.warning("⚠️ Chưa có dữ liệu `daily_clean.parquet`.")


# TRANG 3: STRUCTURAL BREAKS DETECTION

elif menu.startswith("3"):
    st.title("⚡ Trang 3: Phát Hiện Điểm Gãy Cấu Trúc (Structural Breaks)")
    st.markdown("Trực quan hóa các điểm gãy cấu trúc tài chính dựa trên **Chow Test**, **Quandt-Andrews Sup-F**, **CUSUM OLS**, **PELT Algorithm**, và Bộ lọc **Đồng thuận (ít nhất 2 nguồn)**.")

    if "daily" in DATA and not DATA["daily"].empty:
        df_daily = DATA["daily"].copy()
        sub = get_symbol_daily(df_daily, default_symbol(df_daily))
        sub["return"] = sub["close"].pct_change()

        consensus = pd.DataFrame()
        if "breaks" in DATA:
            consensus = DATA["breaks"][DATA["breaks"]["is_consensus_break"]]

        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.subheader("Tham Số Điều Chỉnh PELT")
            pelt_target = st.radio("Chuỗi phân tích PELT", ["Biến động (log biên độ ngày)", "Lợi suất"])
            # Giá trị mặc định của từng chuỗi khớp với run_stage4.py, để số điểm gãy trùng với kết quả đã lưu
            is_return = pelt_target == "Lợi suất"
            if is_return:
                default_multiplier = 4.0
                pen_help = "Penalty = hệ số x ln(n). Mặc định 4 giống giai đoạn 4."
            else:
                default_multiplier = 2.0
                pen_help = ("Penalty = hệ số x ln(n) x tỷ số phương sai dài hạn. Trên dữ liệu mô phỏng không có điểm gãy, "
                            "hệ số 2 báo giả khoảng 5%, hệ số 1 khoảng 53%.")
            pen_multiplier = st.slider(
                "Penalty Multiplier (PELT)",
                min_value=0.5,
                max_value=5.0,
                value=default_multiplier,
                step=0.5,
                key=f"pen_multiplier_{'return' if is_return else 'volatility'}",
                help=pen_help
            )
            min_size_slider = st.slider("Minimum Segment Size (Phiên)", min_value=10, max_value=60, value=20, step=5)

            if is_return:
                pelt_series = sub["return"].dropna()
            else:
                log_range = np.log(sub["high"] / sub["low"])
                pelt_series = np.log(log_range[log_range > 0])

            pelt_res = detect_pelt_breaks(
                pelt_series,
                model="l2",
                min_size=min_size_slider,
                pen_multiplier=pen_multiplier,
                autocorr_adjust=not is_return
            )
            st.write(f"**Số điểm gãy PELT phát hiện**: {len(pelt_res['dates'])}")

            st.subheader("Danh Sách Điểm Gãy Đồng Thuận (≥ 2 Nguồn)")
            if not consensus.empty:
                st.dataframe(consensus[["break_date"]], width="stretch")
            else:
                st.info("Không có điểm gãy nào được từ 2 nguồn trở lên đồng thuận.")
            if "breaks" in DATA and "source" in DATA["breaks"]:
                single = DATA["breaks"][~DATA["breaks"]["is_consensus_break"]]
                if not single.empty:
                    st.markdown("**Chỉ một nguồn phát hiện**")
                    st.dataframe(single[["break_date", "source"]], width="stretch", hide_index=True)

        with col_right:
            st.subheader("Trực Quan Hoá Điểm Gãy Trên Chuỗi Giá")
            fig_brk = go.Figure()
            fig_brk.add_trace(go.Scatter(x=sub.index, y=sub["close"], mode="lines", name="DJI Close"))

            # Điểm gãy PELT theo tham số đang chọn
            for b_dt in pelt_res["dates"]:
                fig_brk.add_vline(x=b_dt, line_width=1, line_dash="dot", line_color="orange")

            # Vẽ các đường thẳng dóng đứng điểm gãy
            if not consensus.empty:
                for b_dt in consensus["break_date"]:
                    fig_brk.add_vline(x=pd.to_datetime(b_dt), line_width=1.5, line_dash="dash", line_color="red")

            fig_brk.update_layout(title="Đỏ: điểm gãy đồng thuận | Cam: PELT theo tham số đang chọn", xaxis_title="Ngày", yaxis_title="Điểm Số")
            st.plotly_chart(fig_brk, width="stretch")

        st.subheader("Kiểm Định CUSUM Trên Biến Động")
        daily_range = np.log(sub["high"] / sub["low"])
        st.plotly_chart(fig_cusum({
            "Bình phương lợi suất": cusum_path(sub["return"], test_volatility=True),
            "Log biên độ ngày": cusum_path(np.log(daily_range[daily_range > 0]), test_volatility=False)
        }), width="stretch")
        st.caption("Đường vượt ra ngoài ngưỡng cho thấy mức biến động trung bình không ổn định trên toàn chuỗi.")

        if "break_tests" in DATA:
            st.subheader("Kết Quả Kiểm Định")
            st.dataframe(DATA["break_tests"], width="stretch", hide_index=True,
                         column_config={"p_value": st.column_config.NumberColumn(format="%.4f"),
                                        "stat": st.column_config.NumberColumn(format="%.3f")})
            st.caption(
                "Chow và CUSUM đã hiệu chỉnh cho việc biến động đi theo cụm (HAC). Khi thử trên dữ liệu mô phỏng "
                "không có điểm gãy, Chow vẫn báo giả khoảng 8-14%, nên p-value sát 0.05 chưa phải bằng chứng chắc chắn."
            )

    else:
        st.warning("⚠️ Chưa có dữ liệu `daily_clean.parquet`.")


# TRANG 4: VOLATILITY ESTIMATORS & BENCHMARK

elif menu.startswith("4"):
    st.title("📊 Trang 4: So Sánh Chỉ Số Biến Động (Volatility Estimators)")
    st.markdown("Đối chiếu 5 công thức ước lượng biến động (**Close-to-Close, Parkinson, Rogers-Satchell, Overnight, Yang-Zhang**) với **5-min Realized Volatility Benchmark**.")

    if "vol_estimates" in DATA and not DATA["vol_estimates"].empty:
        df_vol = DATA["vol_estimates"].copy()

        st.subheader("1. Chuỗi Thời Gian Các Chỉ Số Biến Động (Annualized Volatility)")
        vol_cols = [c for c in df_vol.columns if c.startswith("vol_")]

        selected_vols = st.multiselect("Chọn Estimators Hiển Thị:", vol_cols, default=[c for c in vol_cols if "20" in c][:3])

        if selected_vols:
            fig_vol = px.line(df_vol, y=selected_vols, title="So Sánh Các Volatility Estimators theo Thời Gian")
            st.plotly_chart(fig_vol, width="stretch")

        log_c = np.log(df_vol["close"])
        gap_share = np.log(df_vol["open"] / df_vol["close"].shift(1)).groupby(df_vol.index.year).std() / log_c.diff().groupby(df_vol.index.year).std()
        low_years = [str(y) for y in gap_share.index[gap_share < 0.25]]
        if low_years:
            st.warning(
                f"Năm {', '.join(low_years)}: giá mở cửa của chỉ số gần như bằng giá đóng cửa hôm trước, "
                "nên Overnight và Yang-Zhang bị ước lượng thấp. Dùng Close-to-Close cho các năm này."
            )

        st.subheader("2. Bảng Đánh Giá Sai Số Bias & RMSE so với Realized Volatility Benchmark")
        if "vol_benchmark" in DATA and not DATA["vol_benchmark"].empty:
            st.dataframe(DATA["vol_benchmark"].style.format({
                "bias_mean_error": "{:+.6f}",
                "rmse": "{:.6f}",
                "mae": "{:.6f}",
                "correlation_with_rv": "{:.4f}"
            }), width="stretch")
        else:
            st.info("Chưa có benchmark: cần dữ liệu 1 phút của ít nhất một mã, đủ số phiên cho cửa sổ 20 hoặc 60.")

    else:
        st.warning("⚠️ Chưa có dữ liệu `volatility_estimates.parquet`. Vui lòng chạy `python run_stage5.py`!")


# TRANG 5: INTRADAY, VOLUME PROFILE & DOLLAR BARS

elif menu.startswith("5"):
    st.title("🧊 Trang 5: Intraday & Cấu Trúc Khối Lượng")
    st.markdown(
        "Khảo sát mẫu hình giao dịch trong ngày qua Volume Profile, đường cong "
        "khối lượng Intraday và Dollar Bars."
    )

    tab_intraday, tab_dollar = st.tabs(["Volume Profile & Intraday", "Dollar Bars"])

    with tab_intraday:
        if "intraday_1m" in DATA and not DATA["intraday_1m"].empty:
            symbols_1m = sorted(DATA["intraday_1m"]["symbol"].astype(str).unique())
            if "volume_quality" in DATA:
                quality = DATA["volume_quality"]
                symbols_1m = sorted(quality.loc[quality["reliable"], "symbol"])
                n_bad = int((~quality["reliable"]).sum())
                if n_bad:
                    st.warning(
                        f"Đã ẩn {n_bad}/{len(quality)} mã vì khối lượng 1 phút của nguồn không khớp khối lượng ngày. "
                        "Giá 1 phút của các mã này vẫn dùng được."
                    )
                    with st.expander("Xem kiểm tra khối lượng theo mã"):
                        st.plotly_chart(fig_volume_quality(quality), width="stretch")
                        st.dataframe(quality, width="stretch", hide_index=True)
            if not symbols_1m:
                tab_dollar.warning("Không có mã nào có khối lượng 1 phút đáng tin.")
                st.stop()
            sym_1m = st.selectbox("Chọn mã", symbols_1m, key="symbol_intraday")
            df_1m = last_n_sessions(prepare_adjusted_intraday(DATA["intraday_1m"], sym_1m), 30)
            n_sessions = df_1m["time"].dt.date.nunique()

            col_vp1, col_vp2 = st.columns(2)

            with col_vp1:
                st.subheader("1. Volume Profile (Value Area 70%)")
                vol_prof = compute_volume_profile(df_1m, price_col="close", vol_col="volume", n_bins=30, va_pct=0.70)

                if vol_prof:
                    fig_vp = go.Figure(go.Bar(
                        x=vol_prof["profile_volumes"],
                        y=vol_prof["profile_bins"],
                        orientation='h',
                        marker_color='lightblue'
                    ))
                    fig_vp.add_hline(y=vol_prof["poc_price"], line_color="red", line_width=2, annotation_text=f"POC: {vol_prof['poc_price']:,.1f}")
                    fig_vp.add_hline(y=vol_prof["vah_price"], line_color="green", line_dash="dash", annotation_text=f"VAH: {vol_prof['vah_price']:,.1f}")
                    fig_vp.add_hline(y=vol_prof["val_price"], line_color="green", line_dash="dash", annotation_text=f"VAL: {vol_prof['val_price']:,.1f}")

                    fig_vp.update_layout(title=f"{sym_1m}: Volume Profile {n_sessions} phiên gần nhất", xaxis_title="Khối Lượng Giao Dịch", yaxis_title="Mức Giá")
                    st.plotly_chart(fig_vp, width="stretch")

            with col_vp2:
                st.subheader("2. Mẫu Hình Intraday Volume (Smiles / U-Shape Pattern)")
                u_shape = compute_intraday_u_shape(df_1m, time_col="time", vol_col="volume")

                fig_u = px.line(u_shape, x="minute_of_day", y="volume", title="Intraday Minute Volume Curve (U-Shape)")
                st.plotly_chart(fig_u, width="stretch")
        else:
            st.warning("⚠️ Chưa có dữ liệu `intraday_1m_clean.parquet`. Vui lòng chạy `python run_stage1.py`!")

    with tab_dollar:
        if "dollar_bars" in DATA and not DATA["dollar_bars"].empty:
            df_bars = DATA["dollar_bars"].copy().sort_index()
            if "symbol" in df_bars.columns:
                sym_bars = st.selectbox("Chọn mã", sorted(df_bars["symbol"].unique()), key="symbol_bars")
                df_bars = df_bars[df_bars["symbol"] == sym_bars]
            required_columns = {"symbol", "open", "high", "low", "close", "volume", "dollar_value"}
            missing_columns = required_columns.difference(df_bars.columns)

            if missing_columns:
                st.error(
                    "Dữ liệu `dollar_bars.parquet` thiếu các cột bắt buộc: "
                    + ", ".join(sorted(missing_columns))
                )
            else:
                col1, col2, col3 = st.columns(3)
                col1.metric("Tổng số Dollar Bars", f"{len(df_bars):,}")
                col2.metric(
                    "Tổng giá trị (nến 1 phút)", f"{df_bars['dollar_value'].sum():,.0f}",
                    help="Cộng từ nến 1 phút của Yahoo, thường thấp hơn giá trị giao dịch cả ngày vì nguồn này thiếu một phần khối lượng."
                )
                if "ticks_count" in df_bars.columns:
                    col3.metric("Số tick trung bình / bar", f"{df_bars['ticks_count'].mean():.1f}")
                else:
                    col3.metric("Khối lượng trung bình / bar", f"{df_bars['volume'].mean():,.0f}")

                fig_bars = make_subplots(
                    rows=3,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.04,
                    row_heights=[0.55, 0.2, 0.25],
                    subplot_titles=("OHLC Dollar Bars", "Khối lượng", "Giá trị giao dịch")
                )
                fig_bars.add_trace(
                    go.Candlestick(
                        x=df_bars.index,
                        open=df_bars["open"],
                        high=df_bars["high"],
                        low=df_bars["low"],
                        close=df_bars["close"],
                        name="Dollar Bars"
                    ),
                    row=1,
                    col=1
                )
                fig_bars.add_trace(
                    go.Bar(x=df_bars.index, y=df_bars["volume"], name="Khối lượng"),
                    row=2,
                    col=1
                )
                fig_bars.add_trace(
                    go.Bar(
                        x=df_bars.index,
                        y=df_bars["dollar_value"],
                        name="Giá trị giao dịch"
                    ),
                    row=3,
                    col=1
                )
                fig_bars.update_layout(
                    title="Diễn biến giá và hoạt động giao dịch theo Dollar Bars",
                    xaxis_rangeslider_visible=False,
                    showlegend=False
                )
                fig_bars.update_yaxes(title_text="Giá", row=1, col=1)
                fig_bars.update_yaxes(title_text="Khối lượng", row=2, col=1)
                fig_bars.update_yaxes(title_text="Giá trị", row=3, col=1)
                st.plotly_chart(fig_bars, width="stretch")

                if "bars_kurtosis" in DATA:
                    st.subheader("Dollar Bars So Với Time Bars (Mọi Mã)")
                    kurtosis = DATA["bars_kurtosis"].dropna()
                    n_better = int((kurtosis["kurtosis_dollar_bars"].abs() < kurtosis["kurtosis_time_bars"].abs()).sum())
                    st.plotly_chart(fig_bars_kurtosis(kurtosis), width="stretch")
                    st.caption(f"Dollar bars gần phân phối chuẩn hơn ở {n_better}/{len(kurtosis)} mã. "
                               "Lợi suất tính trong phiên, bỏ gap qua đêm; hai loại bar có số quan sát tương đương.")

                display_columns = [
                    column for column in (
                        "start_time", "open", "high", "low", "close",
                        "volume", "dollar_value", "ticks_count"
                    )
                    if column in df_bars.columns
                ]
                st.subheader("Chi tiết Dollar Bars")
                st.dataframe(
                    df_bars[display_columns].sort_index(ascending=False),
                    width="stretch"
                )
        else:
            st.warning("Chưa có Dollar Bars: chưa chạy `python run_stage2.py`, hoặc không có cổ phiếu nào có khối lượng 1 phút đáng tin.")

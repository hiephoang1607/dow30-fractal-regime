"""
Kiểm thử các hình do run_stage*.py lưu vào figures/ và dashboard, trên dữ liệu giả lập đi qua pipeline thật.
"""
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import run_stage1
import run_stage2
import run_stage3
import run_stage4
import run_stage5
import run_stage6
from src.breaks import CUSUM_CRITICAL_5PCT, cusum_ols_breaks, cusum_path
from src.cleaners import MIN_GOOD_SHARE
from src.config import SETTINGS
from src.figures import plot_accuracy_by_year, plot_bars_kurtosis, plot_confusion_matrices, plot_volume_quality
from src.fractal import mfdfa, phase_randomized_surrogate, shuffle_series
from src.io import default_symbol, get_symbol_daily, read_parquet_optimized
from src.mock_data import generate_mock_data

APP_PATH = SETTINGS.BASE_DIR / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def mock_processed(tmp_path_factory):
    """data/processed tạo từ dữ liệu giả lập; không đụng tới dữ liệu thật của dự án."""
    root = tmp_path_factory.mktemp("project")
    (root / "raw").mkdir()
    daily, intraday = generate_mock_data(start="2024-01-01", end="2024-12-31", intraday_sessions=22)
    daily.to_parquet(root / "raw" / run_stage1.DAILY_RAW_FILE)
    intraday.to_parquet(root / "raw" / run_stage1.INTRADAY_RAW_FILE)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(SETTINGS), "RAW_DATA_DIR", root / "raw")
        patch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", root / "processed")
        patch.setattr(type(SETTINGS), "FIGURES_DIR", root / "figures")
        run_stage1.run_pipeline()
        run_stage2.run_stage2_pipeline()
        run_stage3.run_stage3_pipeline()
        # Dashboard phải chạy được cả khi thiếu kết quả giai đoạn 3 và 6
        for name in ("rolling_hurst.parquet", "fractal_summary.parquet"):
            (root / "processed" / name).unlink()
        run_stage4.run_stage4_pipeline()
        run_stage5.run_stage5_pipeline()
    return root / "processed"


def test_stages_save_their_figures(mock_processed):
    figures = {path.name[:7]: path for path in (mock_processed.parent / "figures").glob("*.png")}
    assert sorted(figures) == ["Hinh_03", "Hinh_04", "Hinh_05", "Hinh_06", "Hinh_07", "Hinh_10",
                               "Hinh_12", "Hinh_13", "Hinh_14", "Hinh_16"]
    assert all(path.stat().st_size > 5_000 for path in figures.values())


@pytest.fixture
def walk_forward():
    """Dự đoán walk-forward giả lập: 2022 có Bear và Bull, 2023 chỉ có Bull."""
    index = pd.bdate_range("2022-01-03", "2023-12-29")
    rng = np.random.default_rng(0)
    wf = pd.DataFrame({"test_year": index.year, "teacher_label": 2, "pred_ma200": 2, "pred_majority": 2,
                       "pred_hmm_filtered": rng.integers(0, 3, len(index))}, index=index)
    wf.iloc[:200, wf.columns.get_loc("teacher_label")] = 0
    return wf


def test_stage6_main_figures_use_saved_results(mock_processed, walk_forward, tmp_path, monkeypatch, capsys):
    """Thiếu kết quả walk-forward thì chỉ có Hình 2; đủ thì có thêm Hình 18, 19, 20."""
    processed = tmp_path / "processed"
    shutil.copytree(mock_processed, processed)
    monkeypatch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", processed)
    monkeypatch.setattr(type(SETTINGS), "FIGURES_DIR", tmp_path / "figures")
    saved = lambda: sorted(path.name[:7] for path in (tmp_path / "figures").glob("*.png"))
    run_stage6.save_main_figures()
    assert saved() == ["Hinh_02"]
    assert "[BỎ QUA]" in capsys.readouterr().out

    pd.DataFrame({"Config": ["ma200+vol", "cau_hinh_moi"], "Bal Accuracy": [0.5, 0.4], "Seed Min": [0.45, 0.4],
                  "Seed Max": [0.55, 0.4], "Diff vs MA200": [0.1, 0.0], "Selected": [True, False]}).to_parquet(
        processed / "regime_model_selection.parquet")
    walk_forward.to_parquet(processed / "regime_walkforward_predictions.parquet")
    run_stage6.summarize_walk_forward(walk_forward).to_parquet(processed / "regime_walkforward.parquet")
    run_stage6.save_main_figures()
    assert saved() == ["Hinh_02", "Hinh_18", "Hinh_19", "Hinh_20"]


def test_walk_forward_figures_show_the_right_numbers(walk_forward):
    fig = plot_confusion_matrices(walk_forward)
    hmm, ma200 = ([text.get_text() for text in ax.texts] for ax in fig.axes[:2])
    plt.close(fig)
    bear = walk_forward[walk_forward["teacher_label"] == 0]
    hits = int((bear["pred_hmm_filtered"] == 0).sum())
    assert hmm[0].split("\n")[0] == str(hits)
    assert ma200[:3] == ["0\n0%", "0\n0%", "200\n100%"]

    summary = run_stage6.summarize_walk_forward(walk_forward)
    fig = plot_accuracy_by_year(summary)
    labels = [label.get_text() for label in fig.axes[0].get_xticklabels()]
    heights = [bar.get_height() for bar in fig.axes[0].containers[0]]
    plt.close(fig)
    assert labels == ["2022\nBear, Bull", "2023\nBull"]
    expected = (walk_forward["teacher_label"] == walk_forward["pred_hmm_filtered"]).groupby(walk_forward["test_year"]).mean()
    assert heights == pytest.approx(expected.tolist())


def test_extra_evaluations_are_skipped_without_saved_predictions(tmp_path, monkeypatch, capsys):
    for name in ("RAW_DATA_DIR", "PROCESSED_DATA_DIR", "FIGURES_DIR"):
        monkeypatch.setattr(type(SETTINGS), name, tmp_path / name)
    run_stage6.run_extra_evaluations()
    assert "[BỎ QUA]" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_dashboard_pages_run_without_errors(mock_processed, monkeypatch):
    """Không có kết quả giai đoạn 3 và 6: các trang phải báo thiếu chứ không lỗi."""
    monkeypatch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", mock_processed)
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page


def test_dashboard_mfdfa_uses_saved_median_seeds(mock_processed, tmp_path, monkeypatch):
    """Trang 2 phải vẽ đúng lần xáo trộn mà giai đoạn 3 đã chọn, không phải seed mặc định."""
    processed = tmp_path / "processed"
    shutil.copytree(mock_processed, processed)
    daily = read_parquet_optimized(processed / "daily_clean.parquet", downcast_float32=False)
    returns = get_symbol_daily(daily, default_symbol(daily))["close"].pct_change().dropna().to_numpy()
    pd.DataFrame([{"mfdfa_shuffled_seed": 50, "mfdfa_surrogate_seed": 60, "mfdfa_n_surrogates": 200}]).to_parquet(
        processed / "fractal_summary.parquet")
    monkeypatch.setattr(type(SETTINGS), "PROCESSED_DATA_DIR", processed)
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[1]).run()
    assert not app.exception
    names = [trace.get("name", "") for chart in app.get("plotly_chart") for trace in json.loads(chart.proto.spec)["data"]]
    for label, series in (("Shuffled", shuffle_series(returns, seed=50)),
                          ("Phase Surrogate", phase_randomized_surrogate(returns, seed=60))):
        assert any(n.startswith(label) and f"Δα={mfdfa(series)['delta_alpha']:.3f}" in n for n in names), names


def test_bars_kurtosis_is_saved_per_stock(mock_processed):
    table = pd.read_parquet(mock_processed / "bars_kurtosis.parquet")
    assert "DJI" not in set(table["symbol"])
    assert table[["kurtosis_time_bars", "kurtosis_dollar_bars"]].notna().all().all()


def test_volume_quality_limit_matches_reliable_flag():
    """Đường ngưỡng trên Hình 3 phải tách đúng mã đáng tin và mã bị loại."""
    for sessions in (19, 20, 23, 40):
        quality = pd.DataFrame({"symbol": list("ABCDE"), "sessions": sessions, "bad_sessions": range(5)})
        quality["reliable"] = quality["bad_sessions"] <= (1 - MIN_GOOD_SHARE) * sessions
        fig = plot_volume_quality(quality)
        limit = fig.axes[0].lines[0].get_ydata()[0]
        plt.close(fig)
        assert ((quality["bad_sessions"] <= limit) == quality["reliable"]).all()


def test_bars_kurtosis_figure_counts_closer_to_normal():
    """So theo trị tuyệt đối, bỏ mã thiếu số liệu."""
    table = pd.DataFrame({"symbol": list("ABCD"), "kurtosis_time_bars": [3.0, 1.0, -0.5, np.nan],
                          "kurtosis_dollar_bars": [1.0, 2.0, 0.1, 1.0]})
    fig = plot_bars_kurtosis(table)
    texts = [text.get_text() for text in fig.axes[0].texts]
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    plt.close(fig)
    assert texts == ["2 mã dollar bars gần chuẩn hơn", "1 mã ngược lại"]
    assert labels == ["A", "C", "B"]


def test_cusum_path_matches_statistic():
    values = pd.Series(np.random.default_rng(0).normal(size=400), index=pd.bdate_range("2023-01-02", periods=400))
    path = cusum_path(values, test_volatility=False)
    assert path.abs().max() == pytest.approx(cusum_ols_breaks(values, test_volatility=False)["stat"])
    assert path.iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert CUSUM_CRITICAL_5PCT == pytest.approx(1.358, abs=1e-3)
    plain = cusum_path(values, test_volatility=False, hac=False)
    expected = (values - values.mean()).cumsum() / (values.std(ddof=0) * np.sqrt(len(values)))
    pd.testing.assert_series_equal(plain, expected)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
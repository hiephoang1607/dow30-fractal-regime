# Dow Jones 30: EDA, Fractal, Structural Breaks & Regime Detection

Phân tích chỉ số Dow Jones Industrial Average (DJI) và 30 cổ phiếu thành phần giai đoạn 2015–2026: thị trường có trí nhớ không, gãy cấu trúc khi nào, và mô hình HMM có nhận diện Bull / Bear / Sideways tốt hơn một quy tắc đơn giản không?

![Giá DJI và trạng thái tham chiếu](figures/Hinh_02_gia_DJI_va_regime_tham_chieu.png)

## Kết quả chính

| Câu hỏi | Kết quả |
| --- | --- |
| Lợi suất DJI có trí nhớ dài hạn không? | **Chưa thấy bằng chứng.** Hurst (DFA) = 0,43, nằm trong khoảng của chuỗi ngẫu nhiên (0,41–0,63) |
| Độ lớn biến động có trí nhớ không? | **Có dấu hiệu mạnh.** Hurst (DFA) của \|lợi suất\| = 0,93 |
| Có tính đa fractal không? | **Có dấu hiệu.** Δα = 0,59, so với 0,40 khi xáo trộn và 0,14 khi ngẫu nhiên hóa pha (trung vị của 200 lần mỗi loại) |
| Có điểm gãy cấu trúc không? | **Bằng chứng yếu.** Chỉ 1 trong 8 kiểm định Chow có ý nghĩa ở mức 5% (COVID, 24/02/2020, trên log biên độ ngày); Sup-F và CUSUM không bác bỏ |
| Dollar bars có gần phân phối chuẩn hơn time bars không? | **Đa số có.** Kurtosis thấp hơn ở 12/16 mã; trung vị 2,76 so với 3,46 |
| HMM có thắng quy tắc MA200 không? | **Không nhất quán**, xem bảng dưới |

### HMM so với quy tắc MA200

| Giai đoạn đánh giá | Chỉ số | HMM | MA200 |
| --- | --- | ---: | ---: |
| DJI 2018–2024, walk-forward | Accuracy | 30,8% | **64,8%** |
| | Balanced accuracy | **60,0%** | 46,1% |
| DJI 2025, hold-out | Accuracy | 52,0% | **78,0%** |
| DJI 1995–2024, lịch sử dài | Accuracy | 53,3% | **58,2%** |
| | Balanced accuracy | **61,3%** | 48,3% |

- HMM chia đều độ chính xác cho 3 trạng thái tốt hơn, nhưng sai nhiều hơn tính theo tổng số phiên vì hay bỏ lỡ Bull.
- Cả 250 phiên của năm 2025 đều là Bull, nên luôn đoán "Bull" cũng đạt 100%. Riêng năm này không đủ để kết luận về mô hình.
- Balanced accuracy 60,0% của HMM bị lạc quan: cấu hình được chọn trên chính giai đoạn 2018–2024.

![Accuracy walk-forward theo năm](figures/Hinh_20_accuracy_walk_forward_theo_nam.png)

**Vì sao [Hình 18](figures/Hinh_18_so_sanh_7_cau_hinh_HMM.png) ghi 0,580 mà bảng trên ghi 60,0%?** Cả hai đều là balanced accuracy của cùng cấu hình (MA200 + độ dốc + σ) trên 2018–2024, chỉ khác cách gộp 5 seed:

| Cách tính | Balanced accuracy | Dùng để |
| --- | ---: | --- |
| Chấm điểm từng seed rồi lấy trung bình 5 điểm | 0,580 (thấp nhất 0,501, cao nhất 0,625) | So sánh và chọn cấu hình (Hình 18) |
| Lấy trung bình xác suất của 5 seed thành một dự đoán, rồi chấm điểm | 0,600 | Dự đoán cuối cùng (bảng trên, Hình 19 và 20) |

![Trạng thái DJI 1995-2024](figures/Hinh_22_trang_thai_DJI_lich_su_dai.png)

**Vì sao Hình 22 khác Hình 19 và 20 ở đoạn 2018–2024?** Cả ba hình dùng cùng cấu hình HMM, cùng nhãn tham chiếu và cùng quy tắc MA200, chỉ khác dữ liệu huấn luyện: HMM ở Hình 19 và 20 học từ năm 2015, còn ở Hình 22 học từ năm 1992. Điểm trên cùng 1.761 phiên của 2018–2024:

| Mô hình | Hình | Accuracy | Balanced accuracy |
| --- | --- | ---: | ---: |
| HMM học từ 2015 | 19, 20 | 30,8% | **60,0%** |
| HMM học từ 1992 | 22 | 42,8% | 42,0% |
| MA200 | 19, 20, 22 | **64,8%** | 46,1% |

Khi học từ 1992, HMM không còn hơn MA200 về balanced accuracy ở giai đoạn này. Lợi thế của HMM trên 2018–2024 vì vậy phụ thuộc vào khoảng dữ liệu huấn luyện, và chưa đủ để kết luận HMM tốt hơn.

## Phương pháp

| Giai đoạn | Script | Nội dung |
| --- | --- | --- |
| 1 | `run_stage1.py` | Làm sạch dữ liệu, xử lý chia tách và cổ tức, kiểm tra khối lượng 1 phút |
| 2 | `run_stage2.py` | EDA, dollar bars và volume bars, mẫu hình khối lượng trong ngày |
| 3 | `run_stage3.py` | Hurst (R/S, DFA), MFDFA, so với chuỗi xáo trộn và chuỗi ngẫu nhiên hóa pha |
| 4 | `run_stage4.py` | Điểm gãy cấu trúc: Chow, Sup-F, CUSUM, PELT |
| 5 | `run_stage5.py` | Volatility: close-to-close, overnight, Parkinson, Yang-Zhang |
| 6 | `run_stage6.py` | Nhận diện trạng thái bằng HMM, walk-forward, lịch sử dài, độ nhạy ngưỡng nhãn |

Cách hạn chế kết luận sai:

- **Walk-forward:** mỗi năm chỉ được dự đoán bằng mô hình học từ các năm trước đó.
- **Hold-out:** train tới hết 2024, đánh giá trên 2025; không dùng dữ liệu 2026 ở bước này.
- **Mốc so sánh:** luôn chấm cùng quy tắc MA200 và nhãn phổ biến nhất.
- **Nhiều seed:** mỗi cấu hình HMM chạy với 5 seed; dự đoán cuối là trung bình xác suất.
- **Kiểm tra độ nhạy:** chấm lại với 39 bộ ngưỡng gán nhãn, và trên Nasdaq (từ 1971), S&P 500 (từ 1950).

## Cài đặt

Cần Python 3.10 đến 3.13 (đã chạy thử trên 3.13).

```bash
git clone https://github.com/hiephoang1607/dow30-fractal-regime.git
cd dow30-fractal-regime
pip install -e .
```

## Cách chạy

**Xem dashboard** (đọc kết quả có sẵn trong `data/processed/`):

```bash
streamlit run app/streamlit_app.py
```

Repo không kèm dữ liệu giá, cần chạy pipeline để tự tải trước.

**Chạy lại từ đầu:**

```bash
python download_data.py
python run_stage1.py          # thêm --mock để thử bằng dữ liệu giả lập
python run_stage2.py
python run_stage3.py
python run_stage4.py
python run_stage5.py
python run_stage6.py
```

Các hình trong `figures/` được vẽ lại khi chạy giai đoạn tương ứng: giai đoạn 2 (Hình 3–7), 3 (Hình 10), 4 (Hình 12–14), 5 (Hình 16) và 6 (Hình 2, 18–20, 22, 23).

Chạy lại giai đoạn 1 sẽ thay dữ liệu cũ và xóa kết quả của các giai đoạn sau, nên cần chạy tiếp từ giai đoạn 2.

<details>
<summary>Tùy chọn của giai đoạn 6</summary>

```bash
python run_stage6.py --figures-only   # chỉ vẽ lại Hình 2, 18, 19, 20 từ kết quả đã lưu (vài giây)
python run_stage6.py --long-only      # chỉ chạy hai đánh giá bổ sung (khoảng 2 phút)
python run_stage6.py --train-long     # huấn luyện lại HMM trên lịch sử dài (thêm khoảng 40 phút với 4 nhân)
python run_stage6.py --refresh-long   # tải lại giá lịch sử dài rồi huấn luyện lại
```

</details>

**Chạy test:**

```bash
pytest
```

## Cấu trúc thư mục

```
├── app/              Dashboard Streamlit
├── data/raw/         Dữ liệu tải từ Yahoo Finance
├── data/processed/   Dữ liệu sạch và kết quả từng giai đoạn
├── figures/          Biểu đồ
├── src/              Code dùng chung (fractal, breaks, volatility, regimes...)
├── tests/            Test
├── download_data.py  Tải dữ liệu
└── run_stage1-6.py   Sáu giai đoạn của pipeline
```

## Dữ liệu

`download_data.py` dùng [`yfinance`](https://github.com/ranaroussi/yfinance) để tải từ Yahoo Finance:

| File trong `data/raw/` | Nội dung | Cột |
| --- | --- | --- |
| `dow30_daily_raw.parquet` | Giá ngày từ 01/2015 | symbol, date, open, high, low, close, adj_close, volume |
| `dow30_1m_raw.parquet` | Nến 1 phút khoảng 30 ngày gần nhất | symbol, time, open, high, low, close, volume |

- `close` đã điều chỉnh chia tách nhưng chưa điều chỉnh cổ tức; `adj_close` đã điều chỉnh cả hai.
- `time` không có múi giờ được hiểu là giờ New York.
- Yahoo chỉ giữ nến 1 phút khoảng 30 ngày. Mỗi lần chạy, script nối thêm vào phần đã lưu, nên hãy chạy ít nhất 3–4 tuần một lần.

`yfinance` không phải sản phẩm của Yahoo. Dữ liệu chỉ dùng cho nghiên cứu và học tập cá nhân.

## Hạn chế

- **Survivorship bias:** danh sách là 30 mã hiện tại, không phải rổ theo từng thời điểm.
- **Ít giai đoạn Bear:** DJI 2018–2024 chỉ có 2 đợt Bear, nên khoảng tin cậy rất rộng.
- **Nhãn tham chiếu do quy tắc đặt ra:** Sideways là 60 phiên liên tiếp trong biên độ dưới 5%. Ngưỡng được chọn từ dữ liệu 2015–2024.
- **Kiểm định điểm gãy thận trọng:** có thể bỏ sót điểm gãy nhỏ, trong khi Chow vẫn báo giả khoảng 8–14% trên dữ liệu mô phỏng.
- **Khối lượng 1 phút của Yahoo hay sai:** 14/31 mã bị loại khỏi phần bars và volume profile.
- **Chưa so được với realized volatility:** cần khoảng 50 phiên có nến 1 phút, hiện mới có 24.
- **Giá mở cửa của chỉ số:** ở vài năm (nhất là 2015–2016) gần bằng giá đóng cửa hôm trước, nên Overnight và Yang-Zhang bị thấp.

## Tài liệu tham khảo

- Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.
- Jake VanderPlas, *Python Data Science Handbook*, O'Reilly.

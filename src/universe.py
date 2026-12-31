"""
Rổ Dow Jones Industrial Average (DJIA) và cách ánh xạ sang mã Yahoo Finance.
Thành phần hiện hành từ 29/06/2026, khi GOOGL thay VZ:
https://press.spglobal.com/2026-06-23-Alphabet-Set-to-Join-and-Honeywell-International-to-Remain-in-Dow-Jones-Industrial-Average

Đây là rổ hiện tại, không phải rổ theo từng thời điểm: phân tích lịch sử trên 30 mã này
có survivorship bias. Các phần chạy trên chỉ số DJI không bị ảnh hưởng.
"""

INDEX_SYMBOL = "DJI"
YAHOO_INDEX_TICKER = "^DJI"

DOW30_SYMBOLS = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
    "GOOGL", "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "WMT",
]

# Mã Yahoo -> mã dùng trong dự án
YAHOO_TICKERS = {YAHOO_INDEX_TICKER: INDEX_SYMBOL, **{s: s for s in DOW30_SYMBOLS}}

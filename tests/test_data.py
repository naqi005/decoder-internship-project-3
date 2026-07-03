import pandas as pd

from tradingbot.data import clean_ohlcv


def test_clean_ohlcv_forward_fills_gap():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"])  # missing 01-03
    df = pd.DataFrame({
        "open": [100, 101, 103],
        "high": [102, 103, 105],
        "low": [99, 100, 102],
        "close": [101, 102, 104],
        "volume": [10, 20, 30],
    }, index=idx)

    cleaned = clean_ohlcv(df)

    assert len(cleaned) == 4  # gap day inserted
    gap_row = cleaned.loc["2024-01-03"]
    assert gap_row["close"] == 102  # forward-filled from 01-02's close
    assert gap_row["open"] == 102
    assert gap_row["high"] == 102
    assert gap_row["low"] == 102
    assert gap_row["volume"] == 0.0
    assert gap_row["was_ffilled"] == True  # noqa: E712


def test_clean_ohlcv_no_gaps_marks_nothing_ffilled():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame({
        "open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3],
        "close": [1, 2, 3], "volume": [1, 1, 1],
    }, index=idx)
    cleaned = clean_ohlcv(df)
    assert not cleaned["was_ffilled"].any()


def test_clean_ohlcv_drops_duplicate_index():
    idx = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    df = pd.DataFrame({
        "open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3],
        "close": [1, 2, 3], "volume": [1, 1, 1],
    }, index=idx)
    cleaned = clean_ohlcv(df)
    assert len(cleaned) == 2
    assert cleaned.loc["2024-01-01", "close"] == 2  # kept the last duplicate
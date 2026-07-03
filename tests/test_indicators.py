import pandas as pd

from tradingbot.indicators import add_moving_averages


def test_moving_averages_basic():
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({"close": [10, 20, 30, 40, 50]}, index=idx)
    out = add_moving_averages(df, fast_period=2, slow_period=3)
    assert pd.isna(out["fast_ma"].iloc[0])
    assert out["fast_ma"].iloc[1] == 15  # mean(10, 20)
    assert out["fast_ma"].iloc[4] == 45  # mean(40, 50)
    assert pd.isna(out["slow_ma"].iloc[1])
    assert out["slow_ma"].iloc[2] == 20  # mean(10, 20, 30)
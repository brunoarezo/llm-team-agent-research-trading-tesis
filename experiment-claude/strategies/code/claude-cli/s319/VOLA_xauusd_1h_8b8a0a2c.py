import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_band": (10, 40, "int"),
    "k_band": (1.0, 3.5, "float"),
    "b_drop": (2, 12, "int"),
    "m_atr": (1.0, 4.0, "float"),
    "l_trend": (50, 300, "int"),
}


def indicators(df, n_band, k_band, b_drop, m_atr, l_trend):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_band_i = int(n_band)
    b_drop_i = int(b_drop)
    l_trend_i = int(l_trend)

    ma_n = close.rolling(n_band_i, min_periods=n_band_i).mean()
    std_n = close.rolling(n_band_i, min_periods=n_band_i).std(ddof=0)
    lower_band = ma_n - k_band * std_n

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(n_band_i, min_periods=n_band_i).mean()

    ret_b = close - close.shift(b_drop_i)

    ma_long = close.rolling(l_trend_i, min_periods=l_trend_i).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_n"] = ma_n
    out["std_n"] = std_n
    out["lower_band"] = lower_band
    out["atr_n"] = atr_n
    out["ret_b"] = ret_b
    out["drop_threshold"] = -m_atr * atr_n
    out["ma_long"] = ma_long
    out["close"] = close
    return out


def generate_signals(df, n_band, k_band, b_drop, m_atr, l_trend):
    ind = indicators(df, n_band, k_band, b_drop, m_atr, l_trend)

    close = df["close"]

    below_band = close < ind["lower_band"]
    vertical_drop = ind["ret_b"] < ind["drop_threshold"]
    above_long_trend = close > ind["ma_long"]

    entries = below_band & vertical_drop & above_long_trend
    entries = entries.fillna(False)

    exits = close > ind["ma_n"]
    exits = exits.fillna(False)

    valid = ind["ma_n"].notna() & ind["atr_n"].notna() & ind["ma_long"].notna()
    entries = entries & valid

    return entries, exits
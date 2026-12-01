import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_channel": (60, 200, "int"),
    "p_in": (0.65, 0.90, "float"),
    "p_out": (0.30, 0.55, "float"),
    "ma_fast": (30, 80, "int"),
    "ma_lag": (10, 40, "int"),
}


def indicators(df, n_channel, p_in, p_out, ma_fast, ma_lag):
    high_n = df["high"].rolling(n_channel, min_periods=n_channel).max()
    low_n = df["low"].rolling(n_channel, min_periods=n_channel).min()
    rango = (high_n - low_n).replace(0, np.nan)

    pos = (df["close"] - low_n) / rango

    ma = df["close"].rolling(ma_fast, min_periods=ma_fast).mean()
    ma_prev = ma.shift(ma_lag)
    ma_slope = ma - ma_prev

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["pos"] = pos
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope"] = ma_slope
    return out


def generate_signals(df, n_channel, p_in, p_out, ma_fast, ma_lag):
    ind = indicators(df, n_channel, p_in, p_out, ma_fast, ma_lag)

    pos = ind["pos"]
    slope_pos = ind["ma_slope"] > 0
    slope_neg = ind["ma_slope"] < 0

    valid = pos.notna() & ind["ma_slope"].notna()

    entries = (pos > p_in) & slope_pos & valid
    exits = ((pos < p_out) | slope_neg) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
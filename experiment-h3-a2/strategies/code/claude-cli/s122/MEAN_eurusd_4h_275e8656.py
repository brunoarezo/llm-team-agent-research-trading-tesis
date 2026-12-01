import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k_sigma, vol_n, hold_max):
    close = df["close"]

    returns = close.pct_change()

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std_returns = returns.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma * (1.0 - k_sigma * std_returns)

    realized_vol = returns.rolling(window=vol_n, min_periods=vol_n).std()
    vol_median = realized_vol.rolling(
        window=vol_n * 4, min_periods=vol_n * 4
    ).median()

    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(
        {
            "ma": ma,
            "std_returns": std_returns,
            "lower_band": lower_band,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_sigma, vol_n, hold_max):
    ind = indicators(df, ma_n, k_sigma, vol_n, hold_max)
    close = df["close"]

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]

    raw_entry = (close < lower_band) & (realized_vol < vol_median)
    raw_entry = raw_entry.fillna(False)

    cross_above_ma = close > ma
    cross_above_ma = cross_above_ma.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if cross_above_ma.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits
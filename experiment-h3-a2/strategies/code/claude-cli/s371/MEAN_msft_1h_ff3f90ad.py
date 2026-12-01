import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.15, 0.40, "float"),
    "ret_thr": (0.003, 0.03, "float"),
    "ma_filter": (30, 150, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, q, ret_thr, ma_filter, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    low_quartile_level = low + q * rng

    in_low_quartile = close < low_quartile_level

    two_bar_ret = close / close.shift(2) - 1.0

    sma = close.rolling(ma_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["low_quartile_level"] = low_quartile_level
    out["in_low_quartile"] = in_low_quartile.astype(float)
    out["two_bar_ret"] = two_bar_ret
    out["sma"] = sma
    out["close"] = close
    return out


def generate_signals(df, q, ret_thr, ma_filter, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    low_quartile_level = low + q * rng
    in_low_quartile = close < low_quartile_level

    cond_two_bars = in_low_quartile & in_low_quartile.shift(1).fillna(False)

    two_bar_ret = close / close.shift(2) - 1.0
    cond_drop = two_bar_ret < -ret_thr

    sma = close.rolling(ma_filter).mean()
    cond_uptrend = close > sma

    entries = cond_two_bars & cond_drop & cond_uptrend
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = None
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.values
    high_arr = high.values
    close_arr = close.values

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_arr[i] > entry_high or bars_in_trade >= hold_max:
                exit_flags[i] = True
                in_position = False
                entry_high = None
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits
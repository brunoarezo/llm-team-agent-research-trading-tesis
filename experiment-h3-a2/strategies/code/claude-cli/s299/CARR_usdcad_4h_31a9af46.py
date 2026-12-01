import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (60, 200, "int"),
    "pull_n": (10, 40, "int"),
    "pull_bars": (2, 8, "int"),
    "atr_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, trend_n, pull_n, pull_bars, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(trend_n).mean()
    pull_ma = close.rolling(pull_n).mean()

    bias = close > trend_ma
    below_pull = close < pull_ma
    below_count = below_pull.rolling(pull_bars).sum()
    pullback_active = below_count >= pull_bars

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_median100 = atr14.rolling(100).median()
    vol_ratio = atr14 / atr_median100

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["pull_ma"] = pull_ma
    out["bias"] = bias
    out["below_count"] = below_count
    out["pullback_active"] = pullback_active
    out["atr14"] = atr14
    out["atr_median100"] = atr_median100
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, trend_n, pull_n, pull_bars, atr_mult, hold_max):
    ind = indicators(df, trend_n, pull_n, pull_bars, atr_mult, hold_max)

    bias = ind["bias"].fillna(False)
    pullback_active = ind["pullback_active"].fillna(False)
    vol_ok = ind["vol_ratio"] <= atr_mult
    vol_ok = vol_ok.fillna(False)

    entries = bias & pullback_active & vol_ok

    close_above_pull = df["close"] > ind["pull_ma"]
    close_above_pull = close_above_pull.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    close_above_arr = close_above_pull.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_above_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "trend_n": (10, 60, "int"),
    "exit_n": (10, 50, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, vol_mult, trend_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    prior_high = close.shift(1).rolling(donchian_n).max()
    vol_avg50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_avg50

    trend_ma = close.rolling(trend_n).mean()
    trend_ma_prev = trend_ma.shift(trend_n)
    trend_slope = trend_ma - trend_ma_prev

    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["trend_slope"] = trend_slope
    out["exit_low"] = exit_low
    return out


def generate_signals(df, donchian_n, vol_mult, trend_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, trend_n, exit_n, hold_max)
    close = df["close"]

    breakout = close > ind["prior_high"]
    vol_confirm = ind["vol_ratio"] >= vol_mult
    regime_ok = ind["trend_slope"] > 0

    entries = (breakout & vol_confirm & regime_ok).fillna(False)

    trailing_exit = close < ind["exit_low"]
    trailing_exit = trailing_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    trailing_exit_arr = trailing_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if trailing_exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
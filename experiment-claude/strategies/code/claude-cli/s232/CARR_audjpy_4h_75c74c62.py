import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "vol_long": (30, 120, "int"),
    "trend_n": (10, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, vol_n, vol_long, trend_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_n).std()

    vol_median = realized_vol.rolling(vol_long).median()

    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, vol_n, vol_long, trend_n, hold_max):
    ind = indicators(df, vol_n, vol_long, trend_n, hold_max)

    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    trend_ma = ind["trend_ma"]
    close = ind["close"]

    vol_compressed = realized_vol < vol_median
    above_trend = close > trend_ma
    below_trend = close < trend_ma
    vol_expanded = realized_vol > vol_median

    entry_signal = vol_compressed & above_trend
    exit_signal_base = vol_expanded | below_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_signal_arr = entry_signal.to_numpy()
    exit_signal_arr = exit_signal_base.to_numpy()
    valid_arr = (~realized_vol.isna() & ~vol_median.isna() & ~trend_ma.isna()).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if in_position:
            bars_in_position += 1
            if exit_signal_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
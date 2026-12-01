import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "close_pos": (0.2, 0.6, "float"),
    "trend_n": (20, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, vol_n, vol_mult, close_pos, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    vol_median_250 = realized_vol.rolling(window=250, min_periods=250).median()

    vol_threshold = vol_median_250 * vol_mult

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["vol_threshold"] = vol_threshold
    out["close_position_in_range"] = close_position_in_range
    out["trend_ma"] = trend_ma
    out["vol_expansion"] = realized_vol > vol_threshold
    out["vol_normalized"] = realized_vol < vol_median_250

    return out


def generate_signals(df, vol_n, vol_mult, close_pos, trend_n, hold_max):
    ind = indicators(df, vol_n, vol_mult, close_pos, trend_n, hold_max)

    close = df["close"]

    entry_condition = (
        ind["vol_expansion"]
        & (ind["close_position_in_range"] > close_pos)
        & (close > ind["trend_ma"])
    )

    valid_data = (
        ind["realized_vol"].notna()
        & ind["vol_median_250"].notna()
        & ind["close_position_in_range"].notna()
        & ind["trend_ma"].notna()
    )

    entry_condition = entry_condition & valid_data

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    vol_norm_exit = ind["vol_normalized"].fillna(False).to_numpy()
    entry_signal = entry_condition.to_numpy()

    in_position = False
    bars_in_position = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = vol_norm_exit[i] or (bars_in_position >= hold_max)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
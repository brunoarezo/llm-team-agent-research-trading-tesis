import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (5, 20, "int"),
    "pct_rango": (0.10, 0.40, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_dias, pct_rango, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    range_max = prev_high.rolling(window=n_dias, min_periods=n_dias).max()
    range_min = prev_low.rolling(window=n_dias, min_periods=n_dias).min()
    range_width = range_max - range_min

    lower_band = range_min + pct_rango * range_width
    median_level = range_min + 0.5 * range_width

    close_n_ago = close.shift(n_dias)

    out = pd.DataFrame(index=df.index)
    out["range_max"] = range_max
    out["range_min"] = range_min
    out["range_width"] = range_width
    out["lower_band"] = lower_band
    out["median_level"] = median_level
    out["close"] = close
    out["close_n_ago"] = close_n_ago
    return out


def generate_signals(df, n_dias, pct_rango, hold_max):
    ind = indicators(df, n_dias, pct_rango, hold_max)

    close = df["close"]
    lower_band = ind["lower_band"]
    median_level = ind["median_level"]
    close_n_ago = ind["close_n_ago"]

    valid = lower_band.notna() & median_level.notna() & close_n_ago.notna()

    in_lower_band = close < lower_band
    extended_down = close < close_n_ago

    entries = valid & in_lower_band & extended_down

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    median_arr = median_level.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (not np.isnan(median_arr[i])) and (close_arr[i] >= median_arr[i])
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
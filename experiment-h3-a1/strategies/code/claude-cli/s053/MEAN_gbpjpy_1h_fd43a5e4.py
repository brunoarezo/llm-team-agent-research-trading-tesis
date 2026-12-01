import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (1.5, 4.0, "float"),
    "h": (3, 20, "int"),
    "stop_mult": (0.1, 0.6, "float"),
    "median_window": (50, 200, "int"),
}


def indicators(df, m, h, stop_mult, median_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    R = high - low
    # mediana de rango de las barras PREVIAS (excluye la barra actual, sin lookahead)
    Rmed = R.shift(1).rolling(window=int(median_window), min_periods=int(median_window)).median()

    R_safe = R.replace(0.0, np.nan)
    close_low_ratio = (close - low) / R_safe

    mid = (high + low) / 2.0
    stop_level = low - stop_mult * R

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["Rmed"] = Rmed
    out["close_low_ratio"] = close_low_ratio
    out["mid"] = mid
    out["stop_level"] = stop_level
    out["range_ratio"] = R / Rmed
    return out


def generate_signals(df, m, h, stop_mult, median_window):
    ind = indicators(df, m, h, stop_mult, median_window)

    hour = df.index.hour
    cond_time = ~((hour >= 21) & (hour < 23))

    cond_range = ind["R"] > (m * ind["Rmed"])
    cond_bearish = df["close"] < df["open"]
    cond_lowclose = ind["close_low_ratio"] < 0.25

    entries_bool = (cond_range & cond_bearish & cond_lowclose & cond_time).fillna(False).astype(bool)

    n = len(df)
    close_arr = df["close"].to_numpy(dtype=float, copy=True)
    entries_arr = entries_bool.to_numpy(copy=True)
    mid_arr = ind["mid"].to_numpy(dtype=float, copy=True)
    stop_arr = ind["stop_level"].to_numpy(dtype=float, copy=True)

    exits_arr = np.zeros(n, dtype=bool)
    h_int = int(h)

    in_position = False
    bars_held = 0
    target = np.nan
    stop = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_arr[i]

            hit_target = (not np.isnan(target)) and price >= target
            hit_time = bars_held >= h_int
            hit_stop = (not np.isnan(stop)) and price < stop

            if hit_target or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                stop = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                target = mid_arr[i]
                stop = stop_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
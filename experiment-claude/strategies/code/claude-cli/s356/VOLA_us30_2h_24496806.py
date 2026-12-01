import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_ma": (10, 40, "int"),
    "range_mult": (1.3, 3.0, "float"),
    "trend_ma": (50, 250, "int"),
    "exit_range_mult": (0.7, 1.1, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, range_ma, range_mult, trend_ma, exit_range_mult, hold_max):
    bar_range = df["high"] - df["low"]
    avg_range_prev = bar_range.shift(1).rolling(range_ma).mean()

    rng_safe = bar_range.replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / rng_safe

    trend_sma = df["close"].rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range_prev"] = avg_range_prev
    out["range_ratio"] = bar_range / avg_range_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["trend_sma"] = trend_sma
    out["above_trend"] = df["close"] > trend_sma
    out["exit_range_ratio"] = bar_range / (avg_range_prev * exit_range_mult)
    return out


def generate_signals(df, range_ma, range_mult, trend_ma, exit_range_mult, hold_max):
    ind = indicators(df, range_ma, range_mult, trend_ma, exit_range_mult, hold_max)

    extreme_range = ind["range_ratio"] > range_mult
    panic_close = ind["close_pos_in_range"] < 0.5
    trend_ok = ind["above_trend"]

    entries = (extreme_range & panic_close & trend_ok).fillna(False)

    normalized = (ind["range_ratio"] < exit_range_mult).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    normalized_arr = normalized.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if normalized_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
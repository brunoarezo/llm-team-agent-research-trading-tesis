import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "range_mult": (1.1, 2.5, "float"),
    "pos_frac": (0.2, 0.5, "float"),
    "trend_n": (30, 150, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, n, range_mult, pos_frac, trend_n, hold_max):
    out = pd.DataFrame(index=df.index)

    bar_range = df["high"] - df["low"]
    median_range = bar_range.rolling(n, min_periods=n).median()

    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = bar_range / median_range

    close_pos_level = df["low"] + pos_frac * bar_range
    out["close_pos_level"] = close_pos_level
    out["mid_range"] = df["low"] + 0.5 * bar_range

    out["volume_prev"] = df["volume"].shift(1)
    out["volume_contraction"] = df["volume"] < out["volume_prev"]

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    out["sma_trend"] = sma_trend

    return out


def generate_signals(df, n, range_mult, pos_frac, trend_n, hold_max):
    ind = indicators(df, n, range_mult, pos_frac, trend_n, hold_max)

    cond_range = ind["range_ratio"] > range_mult
    cond_close_pos = df["close"] < ind["close_pos_level"]
    cond_vol_contraction = ind["volume_contraction"]
    cond_trend = df["close"] > ind["sma_trend"]

    signal_bar = cond_range & cond_close_pos & cond_vol_contraction & cond_trend
    signal_bar = signal_bar.fillna(False)

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    mid_range = ind["mid_range"]

    n_bars = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    mid_arr = mid_range.to_numpy()

    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0
    signal_mid = np.nan

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            close_above_mid = (not np.isnan(signal_mid)) and (close_arr[i] > signal_mid)
            if close_above_mid or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                signal_mid = np.nan
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            signal_mid = mid_arr[i - 1] if i - 1 >= 0 else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
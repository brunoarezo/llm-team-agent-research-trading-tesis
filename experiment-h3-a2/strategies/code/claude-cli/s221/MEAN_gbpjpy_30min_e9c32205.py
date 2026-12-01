import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "med_n": (10, 60, "int"),
    "mult": (1.8, 4.5, "float"),
    "close_pos": (0.2, 0.5, "float"),
    "ma_n": (10, 80, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, med_n, mult, close_pos, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    # mediana del rango de las med_n barras ANTERIORES a la actual (excluye la barra actual)
    median_rng_prev = rng.shift(1).rolling(window=med_n, min_periods=med_n).median()

    rng_ratio = rng / median_rng_prev

    close_position = (close - low) / (high - low)

    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    mid_bar = (high + low) / 2.0

    is_bearish = close < df["open"]

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["median_range_prev"] = median_rng_prev
    out["range_ratio"] = rng_ratio
    out["close_position"] = close_position
    out["ma_close"] = ma_close
    out["mid_bar"] = mid_bar
    out["is_bearish"] = is_bearish

    return out


def generate_signals(df, med_n, mult, close_pos, ma_n, hold_max):
    ind = indicators(df, med_n, mult, close_pos, ma_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_overext = ind["range_ratio"] > mult
    cond_close_low = ind["close_position"] < close_pos
    cond_below_ma = close < ind["ma_close"]
    cond_bearish = ind["is_bearish"]

    entry_cond = cond_overext & cond_close_low & cond_below_ma & cond_bearish
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    entry_arr = entry_cond.values
    mid_bar_vals = ind["mid_bar"].values

    in_position = False
    entry_idx = -1
    target_mid = np.nan
    stop_low = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                in_position = True
                entry_idx = i
                target_mid = mid_bar_vals[i]
                stop_low = low_vals[i]
                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] >= target_mid
            hit_stop = close_vals[i] < stop_low
            timed_out = bars_held >= hold_max

            if hit_target or hit_stop or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_mid = np.nan
                stop_low = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
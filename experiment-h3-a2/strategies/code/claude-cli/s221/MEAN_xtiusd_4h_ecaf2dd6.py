import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "rng_mult": (1.5, 4.5, "float"),
    "lower_third": (0.2, 0.45, "float"),
    "hold_max": (4, 40, "int"),
    "stop_frac": (0.2, 1.5, "float"),
}


def indicators(df, n, rng_mult, lower_third, hold_max, stop_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    # mediana de las n barras PREVIAS (excluye la barra actual: shift(1))
    median_range = bar_range.rolling(window=n, min_periods=n).median().shift(1)

    range_ratio = bar_range / median_range

    # posición del cierre dentro del rango de la barra actual (0 = low, 1 = high)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    prev_close = close.shift(1)
    bearish_close = (close < prev_close).astype(float)

    entry_mid = (high + low) / 2.0
    stop_level = low - stop_frac * bar_range

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "median_range": median_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "bearish_close": bearish_close,
            "entry_mid": entry_mid,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, rng_mult, lower_third, hold_max, stop_frac):
    ind = indicators(df, n, rng_mult, lower_third, hold_max, stop_frac)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    bearish_close = ind["bearish_close"] > 0.5
    entry_mid_series = ind["entry_mid"]
    stop_level_series = ind["stop_level"]

    entry_condition = (
        (range_ratio > rng_mult)
        & (close_pos < lower_third)
        & bearish_close
        & range_ratio.notna()
        & close_pos.notna()
    )

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    entry_mid = np.nan
    stop_level = np.nan

    close_vals = close.values
    entry_cond_vals = entry_condition.values
    entry_mid_vals = entry_mid_series.values
    stop_level_vals = stop_level_series.values

    for i in range(n_bars):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_mid = entry_mid_vals[i]
                stop_level = stop_level_vals[i]
        else:
            bars_held = i - entry_i
            c = close_vals[i]

            hit_target = c >= entry_mid
            hit_time = bars_held >= hold_max
            hit_stop = c < stop_level

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_mid = np.nan
                stop_level = np.nan

    return entries, exits
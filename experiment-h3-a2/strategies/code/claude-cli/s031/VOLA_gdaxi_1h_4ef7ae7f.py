import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n": (5, 60, "int"),
    "atr_lookback": (5, 50, "int"),
    "squeeze_mult": (0.5, 3.0, "float"),
    "trail_atr": (1.0, 5.0, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df, n, atr_lookback, squeeze_mult, trail_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()

    roll_high_n = high.rolling(n, min_periods=n).max()
    roll_low_n = low.rolling(n, min_periods=n).min()
    range_n = roll_high_n - roll_low_n

    threshold = squeeze_mult * atr * math.sqrt(n)
    squeeze = (range_n < threshold).astype(float)

    vol_median_50 = volume.rolling(50, min_periods=50).median()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["range_n"] = range_n
    out["squeeze_threshold"] = threshold
    out["squeeze"] = squeeze
    out["breakout_level"] = roll_high_n
    out["vol_median_50"] = vol_median_50
    return out


def generate_signals(df, n, atr_lookback, squeeze_mult, trail_atr, max_hold):
    ind = indicators(df, n, atr_lookback, squeeze_mult, trail_atr, max_hold)

    close = df["close"]
    volume = df["volume"]
    atr = ind["atr"]

    # Estado y nivel de compresión evaluados en la barra ANTERIOR a la ruptura,
    # y mediana de volumen calculada con datos hasta la barra anterior,
    # para no usar información de la propia barra de ruptura por adelantado.
    squeeze_prev = ind["squeeze"].shift(1)
    breakout_level_prev = ind["breakout_level"].shift(1)
    vol_median_prev = ind["vol_median_50"].shift(1)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sq_prev_vals = squeeze_prev.values
    lvl_prev_vals = breakout_level_prev.values
    volmed_prev_vals = vol_median_prev.values
    close_vals = close.values
    vol_vals = volume.values
    atr_vals = atr.values

    in_position = False
    entry_breakout_level = np.nan
    max_close_since_entry = np.nan
    bars_since_entry = 0

    for i in range(n_bars):
        c = close_vals[i]

        if in_position:
            bars_since_entry += 1
            if c > max_close_since_entry:
                max_close_since_entry = c

            cur_atr = atr_vals[i]
            do_exit = False

            if not np.isnan(cur_atr) and c < max_close_since_entry - trail_atr * cur_atr:
                do_exit = True

            if not do_exit and bars_since_entry >= max_hold:
                atr_for_check = cur_atr if not np.isnan(cur_atr) else 0.0
                if c < entry_breakout_level + 0.5 * atr_for_check:
                    do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                entry_breakout_level = np.nan
                max_close_since_entry = np.nan
                bars_since_entry = 0
            continue

        sq = sq_prev_vals[i]
        lvl = lvl_prev_vals[i]
        volmed = volmed_prev_vals[i]

        if (
            not np.isnan(sq) and sq > 0.5
            and not np.isnan(lvl) and c > lvl
            and not np.isnan(volmed) and vol_vals[i] > volmed
        ):
            entries.iloc[i] = True
            in_position = True
            entry_breakout_level = lvl
            max_close_since_entry = c
            bars_since_entry = 0

    return entries, exits
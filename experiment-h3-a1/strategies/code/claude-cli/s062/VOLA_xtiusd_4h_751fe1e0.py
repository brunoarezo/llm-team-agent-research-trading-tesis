import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (7, 28, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "trend_ma": (20, 100, "int"),
    "hold_max": (4, 30, "int"),
    "stop_mult": (0.5, 2.5, "float"),
}


def indicators(df, atr_period, range_mult, trend_ma, hold_max, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
    atr_median = atr.rolling(atr_period, min_periods=atr_period).median()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    bar_return = close - prev_close

    tick_volume_prev = volume.shift(1)
    volume_declining = volume < tick_volume_prev

    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_return"] = bar_return
    out["volume_declining"] = volume_declining.astype(float)
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, atr_period, range_mult, trend_ma, hold_max, stop_mult):
    ind = indicators(df, atr_period, range_mult, trend_ma, hold_max, stop_mult)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = ind["atr"]
    atr_median = ind["atr_median"]
    true_range = ind["true_range"]
    close_pos_in_range = ind["close_pos_in_range"]
    bar_return = ind["bar_return"]
    volume_declining = ind["volume_declining"].astype(bool)
    trend_sma = ind["trend_sma"]

    capitulation_range = true_range > (range_mult * atr)
    lower_third_close = close_pos_in_range <= (1.0 / 3.0)
    negative_return = bar_return < 0
    above_trend = close > trend_sma

    valid = (
        capitulation_range
        & lower_third_close
        & negative_return
        & volume_declining
        & above_trend
        & atr.notna()
        & atr_median.notna()
        & trend_sma.notna()
        & close_pos_in_range.notna()
    )

    entries = valid.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr.to_numpy()
    atr_median_vals = atr_median.to_numpy()

    in_position = False
    pos_entry_i = -1

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    i = 0
    while i < n:
        if not in_position:
            if entries_arr[i]:
                in_position = True
                pos_entry_i = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                bars_held = 0
            i += 1
            continue
        else:
            entries_arr[i] = False
            bars_held += 1

            atr_i = atr_vals[i]
            atr_med_i = atr_median_vals[i]
            stop_level = entry_low - stop_mult * atr_vals[pos_entry_i]

            hit_target = close_vals[i] > entry_high
            hit_atr_normalize = (not np.isnan(atr_i)) and (not np.isnan(atr_med_i)) and (atr_i < atr_med_i)
            hit_time = bars_held >= hold_max
            hit_stop = close_vals[i] < stop_level

            if hit_target or hit_atr_normalize or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                pos_entry_i = -1
            i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
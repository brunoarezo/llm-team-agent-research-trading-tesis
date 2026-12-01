import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_lookback": (10, 60, "int"),
    "impulse_mult": (1.2, 3.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (3, 24, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, range_lookback, impulse_mult, vol_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    rolling_low = low.rolling(range_lookback).min()
    rolling_high = high.rolling(range_lookback).max()
    rolling_mean = close.rolling(range_lookback).mean()
    range_size = (rolling_high - rolling_low)

    lower_decile_level = rolling_low + 0.1 * range_size

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    median_tr_100 = true_range.rolling(100).median()
    impulse_ratio = true_range / median_tr_100.replace(0, np.nan)

    vol_mean_100 = volume.rolling(100).mean()
    vol_ratio = volume / vol_mean_100.replace(0, np.nan)

    atr_100 = true_range.rolling(100).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["rolling_mean"] = rolling_mean
    out["lower_decile_level"] = lower_decile_level
    out["true_range"] = true_range
    out["median_tr_100"] = median_tr_100
    out["impulse_ratio"] = impulse_ratio
    out["vol_ratio"] = vol_ratio
    out["atr_100"] = atr_100

    return out


def generate_signals(df, range_lookback, impulse_mult, vol_mult, hold_bars, stop_atr):
    ind = indicators(df, range_lookback, impulse_mult, vol_mult, hold_bars, stop_atr)
    close = df["close"]

    cond_lower_decile = close <= ind["lower_decile_level"]
    cond_impulse = ind["impulse_ratio"] > impulse_mult
    cond_volume = ind["vol_ratio"] > vol_mult

    entry_signal = cond_lower_decile & cond_impulse & cond_volume
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    mean_vals = ind["rolling_mean"].values
    atr_vals = ind["atr_100"].values
    entry_vals = entry_signal.values

    in_position = False
    entry_idx = None
    entry_price = None

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            mean_now = mean_vals[i]
            atr_now = atr_vals[i]

            reverted = (not math.isnan(mean_now)) and close_vals[i] >= mean_now
            stopped_out = (
                (not math.isnan(atr_now))
                and close_vals[i] < entry_price - stop_atr * atr_now
            )
            time_exit = bars_held >= hold_bars

            if reverted or stopped_out or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None

    return entries, exits
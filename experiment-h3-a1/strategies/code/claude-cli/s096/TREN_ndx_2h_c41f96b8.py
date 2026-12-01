import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (40, 150, "int"),
    "slope_window": (5, 40, "int"),
    "atr_mult": (1.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_rapida, ma_lenta, slope_window, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_rapida).mean()
    slow_ma = close.rolling(ma_lenta).mean()

    slow_ma_ref = slow_ma.shift(slope_window)
    slow_slope = (slow_ma - slow_ma_ref) / slow_ma_ref

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ma_rapida).mean()

    below_fast = close < fast_ma
    below_fast_prev = below_fast.shift(1)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["below_fast"] = below_fast.astype(float)
    out["below_fast_prev"] = below_fast_prev.astype(float)
    return out


def generate_signals(df, ma_rapida, ma_lenta, slope_window, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_rapida).mean()
    slow_ma = close.rolling(ma_lenta).mean()

    slow_ma_ref = slow_ma.shift(slope_window)
    slow_slope = (slow_ma - slow_ma_ref) / slow_ma_ref
    trend_up = slow_slope > 0

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ma_rapida).mean()

    below_fast_prev = (close.shift(1) < fast_ma.shift(1))
    above_fast_now = close > fast_ma
    above_slow_now = close > slow_ma

    pullback_reentry = below_fast_prev & above_fast_now

    entries_raw = trend_up & pullback_reentry & above_slow_now
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    slow_ma_arr = slow_ma.to_numpy()
    atr_arr = atr.to_numpy()
    entries_raw_arr = entries_raw.to_numpy()

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]
            sm = slow_ma_arr[i]

            exit_signal = False
            if not np.isnan(sm) and c < sm:
                exit_signal = True
            if not np.isnan(target_price) and c >= target_price:
                exit_signal = True
            if bars_in_trade >= hold_max:
                exit_signal = True

            if exit_signal:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                bars_in_trade = 0
        else:
            if entries_raw_arr[i]:
                a = atr_arr[i]
                if not np.isnan(a):
                    entries[i] = True
                    in_position = True
                    entry_price = close_arr[i]
                    target_price = entry_price + atr_mult * a
                    bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
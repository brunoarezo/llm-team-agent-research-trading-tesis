import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "range_mult": (1.0, 2.5, "float"),
    "hold_max": (4, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n, k, range_mult, hold_max, stop_atr):
    close = df["close"]
    ma = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    atr = _atr(df, n)
    lower_band = ma - k * sd
    bar_range = df["high"] - df["low"]

    hour = df.index.hour
    low_liquidity = pd.Series(
        (hour >= 0) & (hour < 6), index=df.index
    )

    two_bar_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))
    range_ok = bar_range < range_mult * atr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["bar_range"] = bar_range
    out["low_liquidity"] = low_liquidity.astype(float)
    out["two_bar_down"] = two_bar_down.astype(float)
    out["range_ok"] = range_ok.astype(float)
    return out


def generate_signals(df, n, k, range_mult, hold_max, stop_atr):
    ind = indicators(df, n, k, range_mult, hold_max, stop_atr)
    close = df["close"]

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    atr = ind["atr"]
    low_liquidity = ind["low_liquidity"] > 0.5
    two_bar_down = ind["two_bar_down"] > 0.5
    range_ok = ind["range_ok"] > 0.5

    valid = ma.notna() & lower_band.notna() & atr.notna()

    entry_condition = (
        low_liquidity
        & (close < lower_band)
        & two_bar_down
        & range_ok
        & valid
    )

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_vals[entry_idx]
            exit_now = False

            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
            continue

        if entry_cond_vals[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
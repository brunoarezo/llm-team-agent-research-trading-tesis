import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (20, 80, "int"),
    "n_atr": (7, 28, "int"),
    "d": (0.8, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_tend, n_atr, d, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    close_1 = close.shift(1)
    close_2 = close.shift(2)
    close_3 = close.shift(3)

    pullback_seq = (close < close_1) & (close_1 < close_2)
    pullback_drop = close_3 - close
    pullback_depth_atr = pullback_drop / atr

    trend_ok = close > sma_tend

    high_1 = high.shift(1)
    high_2 = high.shift(2)
    retrace_high = pd.concat([high, high_1, high_2], axis=1).max(axis=1)

    out = pd.DataFrame(index=df.index)
    out["sma_tend"] = sma_tend
    out["atr"] = atr
    out["pullback_seq"] = pullback_seq
    out["pullback_drop"] = pullback_drop
    out["pullback_depth_atr"] = pullback_depth_atr
    out["trend_ok"] = trend_ok
    out["retrace_high"] = retrace_high
    return out


def generate_signals(df, n_tend, n_atr, d, hold_max):
    close = df["close"]
    ind = indicators(df, n_tend, n_atr, d, hold_max)

    sma_tend = ind["sma_tend"]
    trend_ok = ind["trend_ok"]
    pullback_seq = ind["pullback_seq"]
    pullback_depth_atr = ind["pullback_depth_atr"]
    retrace_high = ind["retrace_high"]

    deep_pullback = pullback_depth_atr > d

    entry_signal = (trend_ok & pullback_seq & deep_pullback).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_high = np.nan

    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_tend.to_numpy()
    retrace_high_arr = retrace_high.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if not np.isnan(close_arr[t]) and not np.isnan(target_high) and close_arr[t] > target_high:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True
            elif not np.isnan(sma_arr[t]) and close_arr[t] < sma_arr[t]:
                exit_now = True

            if exit_now:
                exits_arr[t] = True
                in_position = False
                bars_in_trade = 0
                target_high = np.nan
        else:
            if entry_arr[t]:
                entries_arr[t] = True
                in_position = True
                bars_in_trade = 0
                target_high = retrace_high_arr[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (40, 220, "int"),
    "exit_len": (10, 50, "int"),
    "mom_len": (40, 220, "int"),
    "atr_stop_mult": (2.0, 7.0, "float"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, ma_len, exit_len, mom_len, atr_stop_mult, slope_lag):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_entry = close.rolling(window=ma_len, min_periods=ma_len).mean()
    sma_exit = close.rolling(window=exit_len, min_periods=exit_len).mean()

    momentum = close / close.shift(mom_len) - 1.0

    sma_entry_lag = sma_entry.shift(slope_lag)
    slope = sma_entry - sma_entry_lag

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_entry"] = sma_entry
    out["sma_exit"] = sma_exit
    out["momentum"] = momentum
    out["slope"] = slope
    out["atr"] = atr

    return out


def generate_signals(df, ma_len, exit_len, mom_len, atr_stop_mult, slope_lag):
    close = df["close"]
    ind = indicators(df, ma_len, exit_len, mom_len, atr_stop_mult, slope_lag)

    sma_entry = ind["sma_entry"]
    sma_exit = ind["sma_exit"]
    momentum = ind["momentum"]
    slope = ind["slope"]
    atr = ind["atr"]

    cond_above_ma = close > sma_entry
    cond_momentum = momentum > 0.0
    cond_slope = slope > 0.0

    raw_entry = cond_above_ma & cond_momentum & cond_slope
    raw_entry = raw_entry.fillna(False)

    # Entry takes effect on the bar after the signal (avoid lookahead)
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    # Exit condition 1: close falls below the shorter exit SMA
    exit_ma_cross = (close < sma_exit).fillna(False)

    # Exit condition 2: trailing stop based on ATR, tracked from entry
    n = len(df)
    exit_signal = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exit_ma_arr = exit_ma_cross.to_numpy()

    in_position = False
    running_max_close = -np.inf

    for i in range(n):
        if entries_arr[i] and not in_position:
            in_position = True
            running_max_close = close_arr[i]

        if in_position:
            if close_arr[i] > running_max_close:
                running_max_close = close_arr[i]

            atr_val = atr_arr[i]
            trailing_stop_hit = False
            if not np.isnan(atr_val):
                trailing_stop_hit = close_arr[i] < (running_max_close - atr_stop_mult * atr_val)

            cond_exit = bool(exit_ma_arr[i]) or trailing_stop_hit

            if cond_exit:
                exit_signal[i] = True
                in_position = False
                running_max_close = -np.inf

    exits = pd.Series(exit_signal, index=df.index).astype(bool)
    entries = entries.astype(bool)

    return entries, exits
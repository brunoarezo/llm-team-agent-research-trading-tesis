import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "k_atr": (1.2, 3.5, "float"),
    "vol_lookback": (30, 200, "int"),
    "q_vol": (0.70, 0.95, "float"),
    "ma_largo": (50, 250, "int"),
}


def indicators(df, atr_n, k_atr, vol_lookback, q_vol, ma_largo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_change = close - open_

    vol_threshold = volume.rolling(vol_lookback, min_periods=vol_lookback).quantile(q_vol)
    vol_threshold_prev = vol_threshold.shift(1)

    ma_long = close.rolling(ma_largo, min_periods=ma_largo).mean()

    crash_condition = bar_change < (-k_atr * atr_prev)
    volume_condition = volume > vol_threshold_prev
    structure_condition = close > ma_long

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_change"] = bar_change
    out["vol_threshold_prev"] = vol_threshold_prev
    out["ma_long"] = ma_long
    out["crash_condition"] = crash_condition.astype(float)
    out["volume_condition"] = volume_condition.astype(float)
    out["structure_condition"] = structure_condition.astype(float)
    out["bar_midpoint"] = (high + low) / 2.0

    return out


def generate_signals(df, atr_n, k_atr, vol_lookback, q_vol, ma_largo):
    ind = indicators(df, atr_n, k_atr, vol_lookback, q_vol, ma_largo)
    close = df["close"]

    setup = (
        (ind["crash_condition"] > 0)
        & (ind["volume_condition"] > 0)
        & (ind["structure_condition"] > 0)
    )

    entries = setup.shift(1, fill_value=False).astype(bool)

    hold_max = 20
    midpoint_at_signal = ind["bar_midpoint"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    midpoint_vals = midpoint_at_signal.to_numpy()

    for i in entry_idx:
        target = midpoint_vals[i]
        if np.isnan(target):
            continue
        exit_i = None
        j_max = min(i + hold_max, n - 1)
        for j in range(i, j_max + 1):
            if close_vals[j] >= target:
                exit_i = j
                break
        if exit_i is None:
            exit_i = j_max
        exits.iloc[exit_i] = True

    return entries, exits
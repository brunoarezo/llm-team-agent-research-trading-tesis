import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.2, 3.5, "float"),
    "pos_min": (0.15, 0.6, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_mult": (0.2, 2.0, "float"),
}


def indicators(df, atr_n, k_exp, pos_min, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    bearish = close < open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["bearish"] = bearish
    out["stop_level"] = low - stop_mult * atr
    out["signal_high"] = high
    out["signal_low"] = low
    return out


def generate_signals(df, atr_n, k_exp, pos_min, hold_bars, stop_mult):
    ind = indicators(df, atr_n, k_exp, pos_min, hold_bars, stop_mult)

    close = df["close"]
    n = len(df)

    raw_signal = (
        (ind["range_ratio"] > k_exp)
        & ind["bearish"]
        & (ind["close_pos"] > pos_min)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_target_idx = np.where(raw_signal.to_numpy())[0] + 1
    entry_target_idx = entry_target_idx[entry_target_idx < n]

    entries.iloc[entry_target_idx] = True

    signal_high_arr = ind["signal_high"].to_numpy()
    stop_level_arr = ind["stop_level"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_i = -1
    ref_high = np.nan
    ref_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            exit_now = False

            if close_arr[i] > ref_high:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif close_arr[i] < ref_stop:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if entries.iloc[i] and not in_position:
            in_position = True
            entry_i = i
            signal_i = i - 1
            ref_high = signal_high_arr[signal_i]
            ref_stop = stop_level_arr[signal_i]

    return entries, exits
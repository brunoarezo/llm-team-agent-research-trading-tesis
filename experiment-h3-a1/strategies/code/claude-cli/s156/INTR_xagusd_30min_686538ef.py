import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tick_window": (20, 80, "int"),
    "tick_mult": (1.3, 4.0, "float"),
    "close_pos": (0.15, 0.5, "float"),
    "ret_mult": (0.5, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, tick_window, tick_mult, close_pos, ret_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    tick_avg = volume.rolling(tick_window, min_periods=tick_window).mean()
    tick_ratio = volume / tick_avg

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    bar_return = close - open_
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(tick_window, min_periods=tick_window).mean()
    ret_over_atr = (-bar_return) / atr

    out = pd.DataFrame(index=df.index)
    out["tick_ratio"] = tick_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["ret_over_atr"] = ret_over_atr
    return out


def generate_signals(df, tick_window, tick_mult, close_pos, ret_mult, hold_bars):
    ind = indicators(df, tick_window, tick_mult, close_pos, ret_mult, hold_bars)

    tick_ratio = ind["tick_ratio"]
    close_position = ind["close_position"]
    bar_return = ind["bar_return"]
    ret_over_atr = ind["ret_over_atr"]

    cond_tick = tick_ratio > tick_mult
    cond_close = close_position < close_pos
    cond_ret = (bar_return < 0) & (ret_over_atr > ret_mult)

    entries = (cond_tick & cond_close & cond_ret).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)

    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for idx in entry_idx:
        entry_high = high_vals[idx]
        target_idx = min(idx + hold_bars, n - 1)
        exit_i = target_idx
        for j in range(idx + 1, target_idx + 1):
            if close_vals[j] > entry_high:
                exit_i = j
                break
        exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
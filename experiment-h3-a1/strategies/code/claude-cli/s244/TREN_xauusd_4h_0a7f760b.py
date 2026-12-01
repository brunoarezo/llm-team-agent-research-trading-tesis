import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ema_n": (10, 60, "int"),
    "slope_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "depth_atr": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ema_n, slope_n, atr_n, depth_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema = close.ewm(span=ema_n, adjust=False).mean()
    ema_ref = ema.shift(slope_n)
    ema_slope = ema - ema_ref

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_n, adjust=False).mean()

    depth_threshold = ema - depth_atr * atr
    exit_threshold = ema + 0.5 * atr
    dist_to_ema = close - ema

    out = pd.DataFrame(
        {
            "ema": ema,
            "ema_slope": ema_slope,
            "atr": atr,
            "depth_threshold": depth_threshold,
            "exit_threshold": exit_threshold,
            "dist_to_ema": dist_to_ema,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ema_n, slope_n, atr_n, depth_atr, hold_max):
    ind = indicators(df, ema_n, slope_n, atr_n, depth_atr, hold_max)
    close = df["close"]

    ema = ind["ema"]
    ema_slope = ind["ema_slope"]
    depth_threshold = ind["depth_threshold"]
    exit_threshold = ind["exit_threshold"]

    raw_entry_cond = (ema_slope > 0) & (close < ema) & (close > depth_threshold)

    n = len(df)
    raw_cond_vals = raw_entry_cond.to_numpy()
    close_vals = close.to_numpy()
    exit_th_vals = exit_threshold.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close_vals[i] > exit_th_vals[i]
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_cond_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s
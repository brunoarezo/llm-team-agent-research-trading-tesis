import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (2, 8, "int"),
    "depth_atr": (0.1, 0.5, "float"),
    "target_atr": (0.8, 1.6, "float"),
    "hold_max": (12, 24, "int"),
}


def indicators(df, w_level, depth_atr, target_atr, hold_max):
    low = df["low"]
    high = df["high"]

    prev_low_min = low.shift(1).rolling(window=w_level, min_periods=w_level).min()
    bar_range = (high - low).shift(1)
    scale = bar_range.rolling(window=w_level, min_periods=w_level).mean()

    threshold = prev_low_min - depth_atr * scale

    out = pd.DataFrame(index=df.index)
    out["level"] = prev_low_min
    out["scale"] = scale
    out["threshold"] = threshold
    out["raw_signal"] = (scale > 0) & (low <= threshold)
    return out


def generate_signals(df, w_level, depth_atr, target_atr, hold_max):
    ind = indicators(df, w_level, depth_atr, target_atr, hold_max)
    raw_signal = ind["raw_signal"]
    scale = ind["scale"]

    n = len(df)
    close = df["close"].values
    low = df["low"].values
    sig = raw_signal.values
    scl = scale.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_idx = -1
    u = 0.0

    for t in range(n):
        if not in_pos:
            if sig[t] and not np.isnan(scl[t]) and scl[t] > 0:
                entries[t] = True
                in_pos = True
                entry_price = close[t]
                entry_idx = t
                u = scl[t]
        else:
            bars_held = t - entry_idx
            take_profit = close[t] >= entry_price + target_atr * u
            time_stop = bars_held >= hold_max
            stop_loss = close[t] <= entry_price - 2.0 * u

            if take_profit or time_stop or stop_loss:
                exits[t] = True
                in_pos = False
                entry_price = 0.0
                entry_idx = -1
                u = 0.0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
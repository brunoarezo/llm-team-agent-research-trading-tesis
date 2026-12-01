import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_break": (3, 14, "int"),
    "buf": (0.0, 0.004, "float"),
    "w_long": (15, 70, "int"),
    "hold_max": (12, 36, "int"),
    "w_exit": (2, 12, "int"),
}


def indicators(df, k_break, buf, w_long, hold_max, w_exit):
    close = df["close"]
    high = df["high"]

    prior_high = high.shift(1).rolling(window=k_break, min_periods=k_break).max()
    breakout_level = prior_high * (1.0 + buf)

    close_at_start = close.shift(k_break)
    close_before_window = close.shift(k_break + w_long)
    weak_before = close_at_start < close_before_window

    exit_ma = close.rolling(window=w_exit, min_periods=w_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["breakout_level"] = breakout_level
    out["close_at_start"] = close_at_start
    out["close_before_window"] = close_before_window
    out["weak_before"] = weak_before.astype(float)
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, k_break, buf, w_long, hold_max, w_exit):
    close = df["close"]
    ind = indicators(df, k_break, buf, w_long, hold_max, w_exit)

    cond_breakout = close > ind["breakout_level"]
    cond_weak = ind["weak_before"] > 0.5
    c_t = cond_breakout & cond_weak
    c_t = c_t.fillna(False)

    c_prev = c_t.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    close_vals = close.values
    exit_ma_vals = ind["exit_ma"].values
    c_t_vals = c_t.values
    c_prev_vals = c_prev.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_a = (not np.isnan(exit_ma_vals[i])) and (close_vals[i] < exit_ma_vals[i])
            cond_b = bars_held >= hold_max
            if cond_a or cond_b:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        else:
            if c_t_vals[i] and not c_prev_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits
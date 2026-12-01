import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_window": (40, 220, "int"),
    "fast_window": (5, 40, "int"),
    "slow_thr": (0.05, 1.0, "float"),
    "exit_thr": (0.0, 0.6, "float"),
}


def indicators(df, slow_window, fast_window, slow_thr, exit_thr):
    close = df["close"]

    returns = close.pct_change()
    fast_vol = returns.rolling(window=fast_window, min_periods=fast_window).std()

    slow_mom = close / close.shift(slow_window) - 1.0
    fast_mom = close / close.shift(fast_window) - 1.0

    slow_t = slow_mom / fast_vol
    fast_t = fast_mom / fast_vol

    out = pd.DataFrame(index=df.index)
    out["slow_mom"] = slow_mom
    out["fast_mom"] = fast_mom
    out["fast_vol"] = fast_vol
    out["slow_t"] = slow_t
    out["fast_t"] = fast_t
    return out


def generate_signals(df, slow_window, fast_window, slow_thr, exit_thr):
    ind = indicators(df, slow_window, fast_window, slow_thr, exit_thr)
    slow_t = ind["slow_t"]
    fast_t = ind["fast_t"]

    valid = slow_t.notna() & fast_t.notna()

    entries = (slow_t > slow_thr) & (fast_t > 0.0) & valid
    exits = ((fast_t < -exit_thr) | (slow_t <= 0.0)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
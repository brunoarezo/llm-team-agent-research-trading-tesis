import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (8, 96, "int"),
    "k": (0.2, 1.5, "float"),
    "exit_frac": (0.0, 0.6, "float"),
    "atr_window": (12, 120, "int"),
}


def _atr(df, atr_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, N, k, exit_frac, atr_window):
    close = df["close"]

    atr = _atr(df, atr_window)

    price_change = close - close.shift(N)
    denom = atr * math.sqrt(N)

    mom = price_change / denom.replace(0.0, np.nan)

    exit_level = -exit_frac * k

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["mom"] = mom
    out["entry_level"] = k
    out["exit_level"] = exit_level

    return out


def generate_signals(df, N, k, exit_frac, atr_window):
    ind = indicators(df, N, k, exit_frac, atr_window)
    mom = ind["mom"]
    mom_prev = mom.shift(1)

    exit_level = -exit_frac * k

    entries = (mom > k) & (mom_prev <= k)
    exits = mom < exit_level

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
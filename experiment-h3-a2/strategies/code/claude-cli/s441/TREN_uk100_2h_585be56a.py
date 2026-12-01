import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_window": (10, 150, "int"),
    "atr_window": (10, 80, "int"),
    "entry_z": (0.1, 1.0, "float"),
    "exit_z": (-0.3, 0.3, "float"),
}


def indicators(df, mom_window, atr_window, entry_z, exit_z):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    mom = close - close.shift(mom_window)
    denom = atr * math.sqrt(mom_window)
    denom_safe = denom.replace(0.0, np.nan)

    score = mom / denom_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["momentum"] = mom
    out["score"] = score
    return out


def generate_signals(df, mom_window, atr_window, entry_z, exit_z):
    ind = indicators(df, mom_window, atr_window, entry_z, exit_z)
    score = ind["score"]

    entries = score > entry_z
    exits = score < exit_z

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
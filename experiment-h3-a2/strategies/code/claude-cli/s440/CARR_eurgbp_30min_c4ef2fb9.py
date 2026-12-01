import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drift_window": (60, 1200, "int"),
    "semivar_window": (24, 300, "int"),
    "entry_ratio": (0.5, 1.2, "float"),
    "exit_ratio": (1.0, 2.0, "float"),
}


def indicators(df, drift_window, semivar_window, entry_ratio, exit_ratio):
    close = df["close"]

    sma_now = close.rolling(drift_window, min_periods=drift_window).mean()
    sma_past = sma_now.shift(drift_window)

    drift_up = (close > sma_now) & (sma_now > sma_past)
    drift_down = close < sma_now

    ret = close.pct_change()
    neg_ret = ret.where(ret < 0, 0.0)
    pos_ret = ret.where(ret > 0, 0.0)

    semivar_down = (neg_ret ** 2).rolling(semivar_window, min_periods=semivar_window).mean()
    semivar_up = (pos_ret ** 2).rolling(semivar_window, min_periods=semivar_window).mean()

    eps = 1e-14
    semivar_ratio = semivar_down / (semivar_up + eps)

    entry_asym = semivar_ratio < entry_ratio
    exit_asym = semivar_ratio > exit_ratio

    out = pd.DataFrame(index=df.index)
    out["sma_now"] = sma_now
    out["sma_past"] = sma_past
    out["semivar_down"] = semivar_down
    out["semivar_up"] = semivar_up
    out["semivar_ratio"] = semivar_ratio
    out["drift_up"] = drift_up.astype(float)
    out["drift_down"] = drift_down.astype(float)
    out["entry_asym"] = entry_asym.astype(float)
    out["exit_asym"] = exit_asym.astype(float)

    return out


def generate_signals(df, drift_window, semivar_window, entry_ratio, exit_ratio):
    ind = indicators(df, drift_window, semivar_window, entry_ratio, exit_ratio)

    valid = ind["sma_past"].notna() & ind["semivar_ratio"].notna()

    entries = (ind["drift_up"].astype(bool) & ind["entry_asym"].astype(bool)) & valid
    exits = (ind["exit_asym"].astype(bool) | ind["drift_down"].astype(bool)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
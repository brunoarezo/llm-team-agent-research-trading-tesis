import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (30, 150, "int"),
    "vol_n": (5, 40, "int"),
    "vol_pct": (60.0, 95.0, "float"),
    "vol_lookback": (200, 750, "int"),
    "exit_vol_pct": (80.0, 98.0, "float"),
}


def indicators(df, sma_n, vol_n, vol_pct, vol_lookback, exit_vol_pct):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    returns = close.pct_change()
    realized_vol = returns.rolling(window=vol_n, min_periods=vol_n).std()

    entry_threshold = realized_vol.rolling(
        window=vol_lookback, min_periods=vol_n
    ).quantile(vol_pct / 100.0)

    exit_threshold = realized_vol.rolling(
        window=vol_lookback, min_periods=vol_n
    ).quantile(exit_vol_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["entry_vol_threshold"] = entry_threshold
    out["exit_vol_threshold"] = exit_threshold
    out["above_sma"] = close > sma
    return out


def generate_signals(df, sma_n, vol_n, vol_pct, vol_lookback, exit_vol_pct):
    ind = indicators(df, sma_n, vol_n, vol_pct, vol_lookback, exit_vol_pct)

    close = df["close"]

    above_sma = close > ind["sma"]
    below_sma = close < ind["sma"]

    low_vol = ind["realized_vol"] < ind["entry_vol_threshold"]
    high_vol = ind["realized_vol"] > ind["exit_vol_threshold"]

    valid = ind["sma"].notna() & ind["realized_vol"].notna() & ind["entry_vol_threshold"].notna()

    entries = (above_sma & low_vol & valid).fillna(False)
    exits = (below_sma | high_vol).fillna(False) & valid

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
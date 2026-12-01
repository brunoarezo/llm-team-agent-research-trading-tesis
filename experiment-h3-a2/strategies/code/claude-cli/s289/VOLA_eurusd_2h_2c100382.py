import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 200, "int"),
    "rango_pct": (0.70, 0.98, "float"),
    "centro_frac": (0.10, 0.45, "float"),
    "sma_n": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, lookback, rango_pct, centro_frac, sma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    rng_threshold = rng.rolling(lookback, min_periods=lookback).quantile(rango_pct)
    mid = (high + low) / 2.0
    dist_centro = (close - mid).abs()
    dist_centro_frac = dist_centro / rng.replace(0, np.nan)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["range_threshold"] = rng_threshold
    out["dist_centro_frac"] = dist_centro_frac
    out["sma"] = sma
    out["centro_frac_param"] = centro_frac
    return out


def generate_signals(df, lookback, rango_pct, centro_frac, sma_n, hold_max):
    ind = indicators(df, lookback, rango_pct, centro_frac, sma_n, hold_max)
    close = df["close"]

    cond_rango = ind["range"] > ind["range_threshold"]
    cond_centro = ind["dist_centro_frac"] < centro_frac
    cond_debil = close < ind["sma"]

    entry_signal = (cond_rango & cond_centro & cond_debil).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            exit_by_sma = close.iloc[i] > ind["sma"].iloc[i] if not pd.isna(ind["sma"].iloc[i]) else False
            exit_by_time = (i - entry_idx) >= hold_max
            if exit_by_sma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "entry_z": (1.0, 4.0, "float"),
    "slope_tol": (0.1, 2.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, lookback, entry_z, slope_tol, max_hold):
    close = df["close"]

    sma = close.rolling(lookback).mean()
    sma_prev = sma.shift(lookback)
    slope_pct = (sma - sma_prev) / sma_prev * 100.0

    log_ret = np.log(close / close.shift(1))
    std_ret = log_ret.rolling(lookback).std()

    lower_band = sma - entry_z * std_ret * sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope_pct"] = slope_pct
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["close"] = close
    return out


def generate_signals(df, lookback, entry_z, slope_tol, max_hold):
    ind = indicators(df, lookback, entry_z, slope_tol, max_hold)
    close = df["close"]

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    slope_pct = ind["sma_slope_pct"]

    valid = sma.notna() & lower_band.notna() & slope_pct.notna()

    entry_condition = (
        (close < lower_band)
        & (slope_pct.abs() <= slope_tol)
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_vals = sma.values
    entry_vals = entry_condition.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            reverted = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_held >= max_hold
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits
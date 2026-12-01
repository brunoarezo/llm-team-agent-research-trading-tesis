import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "vol_lookback": (60, 250, "int"),
    "vol_q": (0.5, 0.9, "float"),
    "sma_n": (10, 100, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, vol_n, vol_lookback, vol_q, sma_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_threshold = realized_vol.shift(1).rolling(vol_lookback).quantile(vol_q)

    sma = close.rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["sma"] = sma
    out["low_vol"] = realized_vol < vol_threshold
    out["above_sma"] = close > sma
    out["below_sma"] = close < sma
    out["high_vol"] = realized_vol > vol_threshold
    return out


def generate_signals(df, vol_n, vol_lookback, vol_q, sma_n, hold_max):
    ind = indicators(df, vol_n, vol_lookback, vol_q, sma_n, hold_max)

    low_vol = ind["low_vol"].fillna(False)
    above_sma = ind["above_sma"].fillna(False)
    high_vol = ind["high_vol"].fillna(False)
    below_sma = ind["below_sma"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_cond = (low_vol & above_sma).to_numpy()
    exit_stress = high_vol.to_numpy()
    exit_below_sma = below_sma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_stress[i] or exit_below_sma[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
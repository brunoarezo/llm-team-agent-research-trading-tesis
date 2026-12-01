import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (30, 150, "int"),
    "n_corto": (10, 60, "int"),
    "vol_lookback": (50, 200, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, n_largo, n_corto, vol_lookback, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()

    max_corto_prev = close.shift(1).rolling(n_corto, min_periods=n_corto).max()
    min_corto_prev = close.shift(1).rolling(n_corto, min_periods=n_corto).min()

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(n_corto, min_periods=n_corto).std()

    vol_mediana = vol_realizada.shift(1).rolling(vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["max_corto_prev"] = max_corto_prev
    out["min_corto_prev"] = min_corto_prev
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    return out


def generate_signals(df, n_largo, n_corto, vol_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, vol_lookback, hold_max)

    sma_largo = ind["sma_largo"]
    max_corto_prev = ind["max_corto_prev"]
    min_corto_prev = ind["min_corto_prev"]
    vol_realizada = ind["vol_realizada"].shift(1)
    vol_mediana = ind["vol_mediana"]

    entries = (
        (close > sma_largo)
        & (close > max_corto_prev)
        & (vol_realizada < vol_mediana)
    ).fillna(False)

    exit_cond = (
        (close < sma_largo) | (close < min_corto_prev)
    ).fillna(False)

    entries_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)

    n = len(df)
    pos_open = False
    bars_in_pos = 0
    entry_pointer = 0
    entries_pos = set(entries_idx.tolist())

    for i in range(n):
        if not pos_open:
            if i in entries_pos:
                pos_open = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_cond.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                pos_open = False
                bars_in_pos = 0

    return entries, exits
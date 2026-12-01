import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (4, 16, "int"),
    "n_atr": (7, 30, "int"),
    "k_caida": (1.5, 5.0, "float"),
    "ma_largo": (100, 400, "int"),
    "hold_max": (4, 40, "int"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_caida, n_atr, k_caida, ma_largo, hold_max):
    close = df["close"]

    atr = _atr(df, n_atr)
    close_ref = close.shift(n_caida)
    ret_vol = (close - close_ref) / atr
    ma_long = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    estructura_alcista = close > ma_long

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_ref"] = close_ref
    out["ret_vol"] = ret_vol
    out["ma_long"] = ma_long
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["caida_anomala"] = (ret_vol <= -k_caida).astype(float)

    return out


def generate_signals(df, n_caida, n_atr, k_caida, ma_largo, hold_max):
    close = df["close"]

    ind = indicators(df, n_caida, n_atr, k_caida, ma_largo, hold_max)
    ret_vol = ind["ret_vol"]
    close_ref = ind["close_ref"]
    estructura_alcista = ind["estructura_alcista"] > 0.5

    caida_anomala = ret_vol <= -k_caida

    entries_raw = caida_anomala & estructura_alcista & close_ref.notna() & ind["ma_long"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_close_ref = np.nan

    close_vals = close.values
    close_ref_vals = close_ref.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = close_vals[i] >= entry_close_ref
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_close_ref = np.nan
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                entry_close_ref = close_ref_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_n": (3, 12, "int"),
    "umbral_ret": (-0.02, 0.0, "float"),
    "sma_n": (10, 60, "int"),
    "hold_bars": (2, 4, "int"),
    "dia_min": (1, 3, "int"),
}


def indicators(df, lookback_n, umbral_ret, sma_n, hold_bars, dia_min):
    close = df["close"]
    low = df["low"]

    ret_lookback = close.pct_change(lookback_n)
    sma = close.rolling(sma_n).mean()
    low_lookback = low.rolling(lookback_n).min()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["sma"] = sma
    out["low_lookback"] = low_lookback
    out["dow"] = dow
    return out


def generate_signals(df, lookback_n, umbral_ret, sma_n, hold_bars, dia_min):
    close = df["close"]
    ind = indicators(df, lookback_n, umbral_ret, sma_n, hold_bars, dia_min)

    dow = ind["dow"]
    dias_entrada = [dia_min, dia_min + 1]

    dia_ok = dow.isin(dias_entrada)
    ret_ok = ind["ret_lookback"] < umbral_ret
    sma_ok = close > ind["sma"]

    entries_raw = dia_ok & ret_ok & sma_ok
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_lookback_vals = ind["low_lookback"].values
    entries_vals = entries_raw.values
    close_vals = close.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i] and not np.isnan(low_lookback_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                stop_level = low_lookback_vals[i]
        else:
            hit_time_exit = i >= entry_idx + hold_bars
            hit_stop = close_vals[i] < stop_level
            if hit_time_exit or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
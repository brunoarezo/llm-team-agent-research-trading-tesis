import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (2, 8, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (5, 30, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, n_ventana, k_caida, n_atr, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret_ventana = close / close.shift(n_ventana) - 1.0

    vol_mediana = volume.rolling(window=n_atr, min_periods=n_atr).median()

    caida_umbral = -k_caida * atr / close.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_ventana"] = ret_ventana
    out["vol_mediana"] = vol_mediana
    out["caida_umbral"] = caida_umbral
    out["volumen_bajo"] = volume < vol_mediana
    out["caida_por_iliquidez"] = (ret_ventana < caida_umbral) & out["volumen_bajo"]

    return out


def generate_signals(df, n_ventana, k_caida, n_atr, hold_bars, k_stop):
    ind = indicators(df, n_ventana, k_caida, n_atr, hold_bars, k_stop)
    close = df["close"]
    n = len(df)

    entries = ind["caida_por_iliquidez"].fillna(False)
    entries = entries & entries.index.to_series().reset_index(drop=True).index.to_series().gt(-1).values

    atr = ind["atr"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    bars_since_entry = 0
    exit_flags = np.zeros(n, dtype=bool)
    entry_flags = entries.to_numpy().copy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = close_vals[i] < stop_price
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exit_flags[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                bars_since_entry = 0
                # no permitir reentrada en la misma barra de salida
                continue

        if (not in_position) and entry_flags[i]:
            if not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                stop_price = entry_price - k_stop * atr_vals[i]
                bars_since_entry = 0
            else:
                entry_flags[i] = False

    entries_final = pd.Series(entry_flags, index=df.index) & (~atr.isna())
    exits_final = pd.Series(exit_flags, index=df.index)

    return entries_final, exits_final
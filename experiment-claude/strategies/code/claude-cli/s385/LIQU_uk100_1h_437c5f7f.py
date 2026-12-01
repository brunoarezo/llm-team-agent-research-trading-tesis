import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "rango_mult": (0.8, 2.5, "float"),
    "tercio": (0.15, 0.45, "float"),
    "hold_bars": (1, 3, "int"),
}


def indicators(df, atr_window, rango_mult, tercio, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = rango.rolling(window=atr_window, min_periods=atr_window).mean()

    # posicion del cierre dentro del rango de su propia barra (0 = cerca del low)
    rango_safe = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_safe

    rango_vs_atr = rango / atr

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["rango_vs_atr"] = rango_vs_atr
    out["pos_cierre"] = pos_cierre
    return out


def generate_signals(df, atr_window, rango_mult, tercio, hold_bars):
    ind = indicators(df, atr_window, rango_mult, tercio, hold_bars)

    rango_vs_atr = ind["rango_vs_atr"]
    pos_cierre = ind["pos_cierre"]

    cond_rango = rango_vs_atr > rango_mult
    cond_tercio = pos_cierre < tercio

    entry_signal = (cond_rango & cond_tercio).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    high = df["high"].values
    entry_vals = entry_signal.values

    i = 0
    while i < n:
        if entry_vals[i]:
            entries.iloc[i] = True
            entry_high = high[i]
            exit_idx = None
            # buscar salida anticipada: precio supera el maximo de la barra de entrada
            max_j = min(i + hold_bars, n - 1)
            for j in range(i + 1, max_j + 1):
                if df["close"].values[j] > entry_high:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = max_j
            if exit_idx < n:
                exits.iloc[exit_idx] = True
            # evitar superposicion: continuar busqueda despues de la salida
            i = exit_idx + 1
        else:
            i += 1

    return entries, exits
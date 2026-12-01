import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_window": (10, 60, "int"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, lookback, k_sigma, vol_window, tick_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las últimas `lookback` barras, evaluado con la barra cerrada.
    cum_return = close.pct_change(lookback)

    # Desviación típica de ese retorno de `lookback` barras, medida sobre `vol_window` barras.
    roll_std = cum_return.rolling(vol_window).std()

    # Expansión de actividad (volumen/tics) respecto a su propia media reciente.
    vol_mean = volume.rolling(vol_window).mean()
    vol_ratio = volume / vol_mean

    # Media móvil de `lookback` barras usada como referencia de salida.
    sma = close.rolling(lookback).mean()

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "roll_std": roll_std,
            "vol_ratio": vol_ratio,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, k_sigma, vol_window, tick_mult, hold_max):
    ind = indicators(df, lookback, k_sigma, vol_window, tick_mult, hold_max)

    threshold = -k_sigma * ind["roll_std"]
    entry_cond = (ind["cum_return"] < threshold) & (ind["vol_ratio"] > tick_mult)
    entry_cond = entry_cond.fillna(False)

    close_vals = df["close"].to_numpy()
    sma_vals = ind["sma"].to_numpy()
    entries_arr = entry_cond.to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            sma_ok = (not np.isnan(sma_vals[i])) and close_vals[i] > sma_vals[i]
            hold_ok = bars_in_pos >= hold_max
            if sma_ok or hold_ok:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
                continue  # la barra que cierra no abre una nueva posición

        if (not in_position) and entries_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits
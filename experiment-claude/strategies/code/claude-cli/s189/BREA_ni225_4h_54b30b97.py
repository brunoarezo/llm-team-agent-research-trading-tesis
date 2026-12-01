import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_n, vol_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Canal de ruptura (Donchian alto), excluyendo la barra actual
    canal_alto = high.rolling(donchian_n).max().shift(1)

    # Media de volumen reciente, excluyendo la barra actual
    vol_med = volume.rolling(vol_n).mean().shift(1)
    vol_umbral = vol_med * vol_mult

    # Canal de salida (Donchian bajo, más corto), excluyendo la barra actual
    canal_bajo_salida = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["vol_med"] = vol_med
    out["vol_umbral"] = vol_umbral
    out["canal_bajo_salida"] = canal_bajo_salida
    return out


def generate_signals(df, donchian_n, vol_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_n, vol_mult, exit_n, hold_max)

    close = df["close"]
    volume = df["volume"]

    entry_cond = (close > ind["canal_alto"]) & (volume > ind["vol_umbral"])
    entry_cond = entry_cond.fillna(False)

    exit_price_cond = (close < ind["canal_bajo_salida"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_price_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
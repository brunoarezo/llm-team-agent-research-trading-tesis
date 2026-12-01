import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 200, "int"),
    "ventana_corta": (5, 40, "int"),
    "umbral_z": (1.5, 3.5, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df, ventana, ventana_corta, umbral_z, umbral_salida, hold_max):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(ventana).mean()
    sd = close.rolling(ventana).std()
    z = (close - sma) / sd

    sd_corta = close.rolling(ventana_corta).std()
    sd_corta_prev = sd_corta.shift(ventana_corta)
    vol_comprimiendose = sd_corta < sd_corta_prev

    # minimo de las barras anteriores a la actual (no incluye la barra actual)
    min_low_prev = low.shift(1).rolling(ventana).min()
    no_minimo_absoluto = close > min_low_prev

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sd"] = sd
    out["z"] = z
    out["sd_corta"] = sd_corta
    out["sd_corta_prev"] = sd_corta_prev
    out["vol_comprimiendose"] = vol_comprimiendose.astype(float)
    out["min_low_prev"] = min_low_prev
    out["no_minimo_absoluto"] = no_minimo_absoluto.astype(float)

    return out


def generate_signals(df, ventana, ventana_corta, umbral_z, umbral_salida, hold_max):
    ind = indicators(df, ventana, ventana_corta, umbral_z, umbral_salida, hold_max)
    z = ind["z"]

    entries = (
        (z <= -umbral_z)
        & (ind["vol_comprimiendose"] > 0)
        & (ind["no_minimo_absoluto"] > 0)
    ).fillna(False)

    exit_reversion = (z >= -umbral_salida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    exit_rev_arr = exit_reversion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exit_rev_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
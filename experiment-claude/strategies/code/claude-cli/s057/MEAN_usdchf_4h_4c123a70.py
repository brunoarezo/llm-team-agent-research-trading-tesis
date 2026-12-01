import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "rechazo_min": (0.3, 0.7, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_ma, k, rechazo_min, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    media = close.rolling(n_ma).mean()
    desv = close.rolling(n_ma).std()
    banda_inferior = media - k * desv

    rango = (high - low).replace(0, np.nan)
    posicion_en_rango = (close - low) / rango

    minimo_ventana_previa = low.rolling(n_ma).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["posicion_en_rango"] = posicion_en_rango
    out["minimo_ventana_previa"] = minimo_ventana_previa
    return out


def generate_signals(df, n_ma, k, rechazo_min, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_ma, k, rechazo_min, hold_max)

    condicion_sobreventa = close < ind["banda_inferior"]
    condicion_rechazo = ind["posicion_en_rango"] > rechazo_min

    entries = (condicion_sobreventa & condicion_rechazo).fillna(False)

    salida_reversion = close >= ind["media"]
    salida_stop = close < ind["minimo_ventana_previa"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_reversion_arr = salida_reversion.fillna(False).to_numpy()
    salida_stop_arr = salida_stop.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_reversion_arr[i] or salida_stop_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
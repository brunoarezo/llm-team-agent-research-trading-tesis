import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (50, 200, "int"),
    "n_banda": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_larga, n_banda, k_banda, hold_max):
    close = df["close"]

    ma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    ma_banda = close.rolling(window=n_banda, min_periods=n_banda).mean()
    sd_banda = close.rolling(window=n_banda, min_periods=n_banda).std()

    banda_inferior = ma_banda - k_banda * sd_banda

    distancia_banda = close - banda_inferior
    tendencia_alcista = (close > ma_larga).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_banda"] = ma_banda
    out["sd_banda"] = sd_banda
    out["banda_inferior"] = banda_inferior
    out["distancia_banda"] = distancia_banda
    out["tendencia_alcista"] = tendencia_alcista
    return out


def generate_signals(df, n_larga, n_banda, k_banda, hold_max):
    close = df["close"]

    ma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    ma_banda = close.rolling(window=n_banda, min_periods=n_banda).mean()
    sd_banda = close.rolling(window=n_banda, min_periods=n_banda).std()

    banda_inferior = ma_banda - k_banda * sd_banda

    estructura_alcista = close > ma_larga
    retroceso_extremo = close < banda_inferior

    entries = (estructura_alcista & retroceso_extremo).fillna(False)

    salida_reversion = close > ma_banda
    salida_invalidacion = close < ma_larga

    n = len(df)
    entries_arr = entries.to_numpy()
    salida_reversion_arr = salida_reversion.fillna(False).to_numpy()
    salida_invalidacion_arr = salida_invalidacion.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = (
                salida_reversion_arr[i]
                or salida_invalidacion_arr[i]
                or barras_en_posicion >= hold_max
            )
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
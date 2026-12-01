import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_caida": (1.0, 3.5, "float"),
    "mult_tics": (1.1, 3.0, "float"),
    "pct_mecha": (0.1, 0.6, "float"),
    "ventana_vol": (20, 200, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, k_caida, mult_tics, pct_mecha, ventana_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(ventana_vol, min_periods=ventana_vol).std()
    umbral_caida = -k_caida * vol_std

    vol_mediana = volume.rolling(ventana_vol, min_periods=ventana_vol).median()
    ratio_tics = volume / vol_mediana

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    ventana_salida = max(3, ventana_vol // 8)
    media_salida = close.rolling(ventana_salida, min_periods=ventana_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["umbral_caida"] = umbral_caida
    out["ratio_tics"] = ratio_tics
    out["posicion_cierre"] = posicion_cierre
    out["media_salida"] = media_salida
    return out


def generate_signals(df, k_caida, mult_tics, pct_mecha, ventana_vol, hold_max):
    close = df["close"]
    ind = indicators(df, k_caida, mult_tics, pct_mecha, ventana_vol, hold_max)

    desplome = ind["ret"] < ind["umbral_caida"]
    actividad_extrema = ind["ratio_tics"] > mult_tics
    absorcion = ind["posicion_cierre"] >= pct_mecha

    señal_entrada = desplome & actividad_extrema & absorcion
    señal_entrada = señal_entrada.fillna(False)

    recupero = close > ind["media_salida"]
    recupero = recupero.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    señal_arr = señal_entrada.to_numpy()
    recupero_arr = recupero.to_numpy()

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            if recupero_arr[i] or barras_transcurridas >= hold_max:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
        else:
            if señal_arr[i]:
                entries[i] = True
                en_posicion = True
                barra_entrada = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
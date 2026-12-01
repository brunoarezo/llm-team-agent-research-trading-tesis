import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "act_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, k, act_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    media = close.rolling(n).mean()
    desv = close.rolling(n).std()
    banda_inferior = media - k * desv

    vol_media_reciente = volume.rolling(act_n).mean()
    vol_media_previa = vol_media_reciente.shift(act_n)

    actividad_decreciente = vol_media_reciente < vol_media_previa

    vol_max_n = volume.rolling(n).max()
    no_es_pico_volumen = volume < vol_max_n

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["vol_media_reciente"] = vol_media_reciente
    out["vol_media_previa"] = vol_media_previa
    out["actividad_decreciente"] = actividad_decreciente
    out["vol_max_n"] = vol_max_n
    out["no_es_pico_volumen"] = no_es_pico_volumen

    return out


def generate_signals(df, n, k, act_n, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, act_n, hold_max)

    condicion_precio = close < ind["banda_inferior"]
    condicion_actividad = ind["actividad_decreciente"]
    condicion_no_pico = ind["no_es_pico_volumen"]

    entradas_raw = condicion_precio & condicion_actividad & condicion_no_pico
    entradas_raw = entradas_raw.fillna(False)

    cruce_media = close > ind["media"]
    cruce_media = cruce_media.fillna(False)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    cruce_arr = cruce_media.to_numpy()

    for i in range(n_bars):
        if not en_posicion:
            if entradas_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_media = cruce_arr[i]
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits
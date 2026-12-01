import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "vol_n": (5, 30, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, ma_rapida, ma_lenta, vol_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma_fast = close.rolling(ma_rapida).mean()
    ma_slow = close.rolling(ma_lenta).mean()

    vol_media = volume.rolling(vol_n).mean()
    vol_mediana_larga = volume.rolling(vol_n * 3).median()

    canal_min = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["vol_media"] = vol_media
    out["vol_mediana_larga"] = vol_mediana_larga
    out["canal_min"] = canal_min
    out["ma_diff"] = ma_fast - ma_slow
    return out


def generate_signals(df, ma_rapida, ma_lenta, vol_n, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_rapida, ma_lenta, vol_n, exit_n, hold_max)

    tendencia_alcista = ind["ma_fast"] > ind["ma_slow"]
    participacion_alta = ind["vol_media"] > ind["vol_mediana_larga"]

    entries = (tendencia_alcista & participacion_alta).fillna(False)

    cruce_bajista = (ind["ma_fast"] < ind["ma_slow"]).fillna(False)
    salida_canal = (close < ind["canal_min"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    cruce_bajista_arr = cruce_bajista.to_numpy()
    salida_canal_arr = salida_canal.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = cruce_bajista_arr[i] or salida_canal_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_pos = 0

    return entries, exits
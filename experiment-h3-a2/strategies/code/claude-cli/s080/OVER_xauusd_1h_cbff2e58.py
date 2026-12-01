import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (5, 9, "int"),
    "ma_n": (10, 60, "int"),
    "hold_max": (6, 16, "int"),
}


def indicators(df, hora_entrada, hora_salida, ma_n, hold_max):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # 0=lunes ... 4=viernes

    es_hora_entrada = pd.Series(hour == hora_entrada, index=idx)
    es_hora_salida = pd.Series(hour == hora_salida, index=idx)
    dia_habil_valido = pd.Series(dow < 4, index=idx)  # lunes a jueves
    sobre_media = close > ma

    out = pd.DataFrame(index=idx)
    out["close"] = close
    out["ma"] = ma
    out["hour_utc"] = hour
    out["dow"] = dow
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    out["dia_habil_valido"] = dia_habil_valido
    out["sobre_media"] = sobre_media
    return out


def generate_signals(df, hora_entrada, hora_salida, ma_n, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, ma_n, hold_max)

    condicion_entrada = (
        ind["es_hora_entrada"]
        & ind["dia_habil_valido"]
        & ind["sobre_media"].fillna(False)
    )
    condicion_salida_hora = ind["es_hora_salida"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_arr = condicion_entrada.to_numpy()
    cond_salida_arr = condicion_salida_hora.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            forzar_cierre = barras_en_posicion >= hold_max
            if cond_salida_arr[i] or forzar_cierre:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 2.5, "float"),
    "hora_ini": (0, 23, "int"),
    "hold_max": (4, 20, "int"),
}

def indicators(df, ma_n, k, hora_ini, hold_max):
    close = df["close"]

    media = close.rolling(ma_n).mean()
    retornos = close.pct_change()
    desviacion = retornos.rolling(ma_n).std()

    banda_inferior = media - k * desviacion * close

    horas = df.index.hour
    duracion = 4
    ventana_horas = [(hora_ini + h) % 24 for h in range(duracion)]
    en_ventana = pd.Series(np.isin(horas, ventana_horas), index=df.index)

    hora_del_dia = pd.Series(horas, index=df.index)
    vol_mediana_hora = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask_h = hora_del_dia == h
        vol_mediana_hora[mask_h] = (
            df["volume"].where(mask_h).rolling(50, min_periods=1).median()[mask_h]
        )

    volumen_bajo = df["volume"] < vol_mediana_hora

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["en_ventana"] = en_ventana
    out["vol_mediana_hora"] = vol_mediana_hora
    out["volumen_bajo"] = volumen_bajo
    return out

def generate_signals(df, ma_n, k, hora_ini, hold_max):
    ind = indicators(df, ma_n, k, hora_ini, hold_max)
    close = df["close"]

    condicion_entrada = (
        ind["en_ventana"]
        & (close < ind["banda_inferior"])
        & ind["volumen_bajo"]
        & ind["media"].notna()
        & ind["desviacion"].notna()
        & ind["vol_mediana_hora"].notna()
    )

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media"].to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close_arr[i] > media_arr[i] or barras_en_posicion >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_arr[i]:
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits
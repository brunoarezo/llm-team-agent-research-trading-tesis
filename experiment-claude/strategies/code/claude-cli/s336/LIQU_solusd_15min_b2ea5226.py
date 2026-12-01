import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "hora_ini": (0, 6, "int"),
    "ancho_horas": (2, 8, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n, k, hora_ini, ancho_horas, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n, min_periods=n).mean()
    desv = close.rolling(n, min_periods=n).std()
    umbral_inferior = media - k * desv

    rango = (high - low).replace(0, np.nan)
    pos_rebote = (close - low) / rango
    pos_rebote = pos_rebote.fillna(0.0)

    horas = pd.Series(df.index.hour, index=df.index)
    inicio = hora_ini % 24
    ancho = max(int(ancho_horas), 1)
    offset = (horas - inicio) % 24
    en_tramo_horario = offset < ancho

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["umbral_inferior"] = umbral_inferior
    out["pos_rebote"] = pos_rebote
    out["en_tramo_horario"] = en_tramo_horario
    return out


def generate_signals(df, n, k, hora_ini, ancho_horas, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, hora_ini, ancho_horas, hold_max)

    caida_extrema = close < ind["umbral_inferior"]
    absorcion = ind["pos_rebote"] > 0.5
    datos_validos = ind["media"].notna() & ind["desv"].notna()

    entries = ind["en_tramo_horario"] & caida_extrema & absorcion & datos_validos
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n_bars):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close.iloc[i]
            media_actual = ind["media"].iloc[i]
            salir_por_media = (not pd.isna(media_actual)) and precio_actual > media_actual
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if (not en_posicion) and entries.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits
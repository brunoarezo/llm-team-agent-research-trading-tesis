import pandas as pd
import numpy as np

PARAM_SPACE = {
    "banda_n": (10, 60, "int"),
    "k": (1.2, 3.2, "float"),
    "tend_n": (60, 300, "int"),
    "pendiente_max": (0.005, 0.05, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, banda_n, k, tend_n, pendiente_max, hold_max):
    close = df["close"]

    m = close.rolling(banda_n).mean()
    s = close.rolling(banda_n).std()
    banda_inferior = m - k * s

    tend = close.rolling(tend_n).mean()
    tend_ref = tend.shift(banda_n)
    pendiente = (tend / tend_ref - 1.0).abs()

    rango_lateral = pendiente < pendiente_max

    out = pd.DataFrame(index=df.index)
    out["media"] = m
    out["desviacion"] = s
    out["banda_inferior"] = banda_inferior
    out["tendencia_larga"] = tend
    out["pendiente"] = pendiente
    out["rango_lateral"] = rango_lateral

    return out


def generate_signals(df, banda_n, k, tend_n, pendiente_max, hold_max):
    close = df["close"]
    ind = indicators(df, banda_n, k, tend_n, pendiente_max, hold_max)

    cruce_inferior = close < ind["banda_inferior"]
    condicion_entrada = cruce_inferior & ind["rango_lateral"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_pct = 0.02  # stop fijo razonable, no es un parámetro libre de escalado

    en_posicion = False
    precio_entrada = 0.0
    barras_en_posicion = 0

    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media"].to_numpy()

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_arr[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            precio_actual = close_arr[i]
            media_actual = media_arr[i]

            vuelta_media = not np.isnan(media_actual) and precio_actual >= media_actual
            tiempo_agotado = barras_en_posicion >= hold_max
            stop_tocado = precio_actual < precio_entrada * (1 - stop_pct)

            if vuelta_media or tiempo_agotado or stop_tocado:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits
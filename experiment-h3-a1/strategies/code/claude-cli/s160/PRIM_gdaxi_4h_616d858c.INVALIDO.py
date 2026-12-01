import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 21, "int"),
    "hora_salida": (5, 13, "int"),
    "caida_max": (0.005, 0.04, "float"),
    "tend_n": (2, 12, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, hora_cierre, hora_salida, caida_max, tend_n, hold_max):
    close = df["close"]

    ret_barra = np.log(close / close.shift(1))

    tend_acum = ret_barra.rolling(window=tend_n, min_periods=tend_n).sum()

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_cierre = (hora == hora_cierre).astype(int)
    es_hora_salida = (hora == hora_salida).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["tend_acum"] = tend_acum
    out["hora"] = hora
    out["es_hora_cierre"] = es_hora_cierre
    out["es_hora_salida"] = es_hora_salida
    return out


def generate_signals(df, hora_cierre, hora_salida, caida_max, tend_n, hold_max):
    ind = indicators(df, hora_cierre, hora_salida, caida_max, tend_n, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_entrada = (
        ind["es_hora_cierre"].astype(bool)
        & (ind["ret_barra"] > -caida_max)
        & (ind["tend_acum"] > 0)
    )

    es_salida_hora = ind["es_hora_salida"].astype(bool)

    en_posicion = False
    barras_en_posicion = 0
    idx_entrada = -1

    for i in range(n):
        if not en_posicion:
            if condicion_entrada.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                idx_entrada = i
        else:
            barras_en_posicion += 1
            salida_por_hora = es_salida_hora.iloc[i] and i > idx_entrada
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_hora or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                idx_entrada = -1

    return entries, exits
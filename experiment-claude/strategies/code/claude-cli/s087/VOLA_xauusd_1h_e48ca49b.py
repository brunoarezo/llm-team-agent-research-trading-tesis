import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "hora_salida": (0, 8, "int"),
    "rango_n": (2, 12, "int"),
    "rango_max": (1.2, 4.0, "float"),
    "hold_max": (6, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_cierre, hora_salida, rango_n, rango_max, hold_max):
    close = df["close"]
    tr = _true_range(df)
    tr_norm = tr / close.replace(0, np.nan)

    rango_reciente = tr_norm.rolling(rango_n, min_periods=rango_n).mean()
    mediana_60 = tr_norm.rolling(60, min_periods=20).median()
    ratio_rango = rango_reciente / mediana_60.replace(0, np.nan)

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_cierre = (hora == hora_cierre)
    es_hora_salida = (hora == hora_salida)

    out = pd.DataFrame(index=df.index)
    out["tr_norm"] = tr_norm
    out["rango_reciente"] = rango_reciente
    out["mediana_60"] = mediana_60
    out["ratio_rango"] = ratio_rango
    out["es_hora_cierre"] = es_hora_cierre.astype(float)
    out["es_hora_salida"] = es_hora_salida.astype(float)
    return out


def generate_signals(df, hora_cierre, hora_salida, rango_n, rango_max, hold_max):
    ind = indicators(df, hora_cierre, hora_salida, rango_n, rango_max, hold_max)

    ratio_rango = ind["ratio_rango"]
    es_hora_cierre = ind["es_hora_cierre"].astype(bool)
    es_hora_salida = ind["es_hora_salida"].astype(bool)

    filtro_dislocacion = ratio_rango <= rango_max
    filtro_valido = ratio_rango.notna()

    entries = es_hora_cierre & filtro_dislocacion & filtro_valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.values
    salida_hora_arr = es_hora_salida.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_hora_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
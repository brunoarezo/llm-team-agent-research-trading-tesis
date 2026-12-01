import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "barras_debilidad": (2, 20, "int"),
    "umbral_debilidad": (0.0, 2.5, "float"),
    "barras_manten": (4, 20, "int"),
}


def indicators(df, dia_entrada, barras_debilidad, umbral_debilidad, barras_manten):
    ret_4h = df["close"].pct_change()

    ret_acum_debilidad = (
        df["close"] / df["close"].shift(barras_debilidad) - 1.0
    )

    vol_60 = ret_4h.rolling(60, min_periods=20).std()

    umbral_dinamico = -umbral_debilidad * vol_60

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    es_primera_barra_dia = (dia_semana != dia_semana.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_4h"] = ret_4h
    out["ret_acum_debilidad"] = ret_acum_debilidad
    out["vol_60"] = vol_60
    out["umbral_dinamico"] = umbral_dinamico
    out["dia_semana"] = dia_semana
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)

    return out


def generate_signals(df, dia_entrada, barras_debilidad, umbral_debilidad, barras_manten):
    ind = indicators(df, dia_entrada, barras_debilidad, umbral_debilidad, barras_manten)

    es_dia_objetivo = ind["dia_semana"] == dia_entrada
    es_primera_barra = ind["es_primera_barra_dia"] == 1.0

    condicion_debilidad = ind["ret_acum_debilidad"] < ind["umbral_dinamico"]

    entries = (es_dia_objetivo & es_primera_barra & condicion_debilidad).fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_pos = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_pos + barras_manten
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits
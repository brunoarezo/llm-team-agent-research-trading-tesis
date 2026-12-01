import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
    "dias_mask": (0, 6, "int"),
}

# Codificación de dias_mask (entero -> conjunto de dias habilitados):
# Se usa un esquema discreto pequeño y acotado para no crear pseudo-parametros
# continuos: cada valor entero selecciona uno de 7 subconjuntos predefinidos
# de dias de la semana (0=lunes ... 4=viernes), construidos alrededor de la
# hipotesis de lunes/jueves.
_DIAS_SETS = {
    0: {0},
    1: {3},
    2: {0, 3},
    3: {0, 1, 3},
    4: {0, 3, 4},
    5: {0, 1, 2, 3},
    6: {0, 1, 2, 3, 4},
}


def _dias_habilitados(dias_mask):
    idx = int(round(dias_mask)) % len(_DIAS_SETS)
    return _DIAS_SETS[idx]


def indicators(df, ma_n, k, hold_max, dias_mask):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sigma = close.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)

    banda_inferior = ma - k * sigma
    distancia = (close - ma) / sigma.replace(0, np.nan)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    habilitados = _dias_habilitados(dias_mask)
    dia_activo = dow.isin(habilitados)

    out = pd.DataFrame(
        {
            "ma": ma,
            "sigma": sigma,
            "banda_inferior": banda_inferior,
            "distancia_normalizada": distancia,
            "dia_semana": dow,
            "dia_activo": dia_activo.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k, hold_max, dias_mask):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_n, k, hold_max, dias_mask)
    ma = ind["ma"]
    banda_inferior = ind["banda_inferior"]
    dia_activo = ind["dia_activo"].astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ma.notna() & banda_inferior.notna()
    cond_entrada_base = (close < banda_inferior) & dia_activo & valid

    close_vals = close.values
    ma_vals = ma.values
    cond_entrada_vals = cond_entrada_base.values

    in_position = False
    barras_en_pos = 0

    for i in range(n):
        if not in_position:
            if cond_entrada_vals[i]:
                entries[i] = True
                in_position = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_ma or salir_por_tiempo:
                exits[i] = True
                in_position = False
                barras_en_pos = 0

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas
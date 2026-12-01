import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 17, "int"),
    "dias_objetivo_mask": (1, 31, "int"),
    "ret_n": (4, 16, "int"),
    "hold_bars": (2, 12, "int"),
}


def _dias_objetivo(dias_objetivo_mask):
    dias = []
    for i in range(5):
        if (dias_objetivo_mask >> i) & 1:
            dias.append(i)
    if not dias:
        dias = [1]
    return dias


def indicators(df, hora_entrada, dias_objetivo_mask, ret_n, hold_bars):
    idx = df.index
    hora = idx.hour
    dow = idx.dayofweek
    fecha = idx.normalize()

    dias = _dias_objetivo(dias_objetivo_mask)
    es_dia_objetivo = np.isin(dow, dias)
    es_hora_entrada = (hora == hora_entrada)

    close = df["close"]

    apertura_diaria = close.groupby(fecha).transform("first")
    ret_sesion_acum = close / apertura_diaria - 1.0

    min_prev_n = df["low"].rolling(window=ret_n, min_periods=ret_n).min().shift(1)

    out = pd.DataFrame(index=idx)
    out["hora"] = hora
    out["dow"] = dow
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["ret_sesion_acum"] = ret_sesion_acum
    out["min_prev_n"] = min_prev_n
    return out


def generate_signals(df, hora_entrada, dias_objetivo_mask, ret_n, hold_bars):
    ind = indicators(df, hora_entrada, dias_objetivo_mask, ret_n, hold_bars)

    condicion_entrada = (
        (ind["es_dia_objetivo"] > 0.5)
        & (ind["es_hora_entrada"] > 0.5)
        & (ind["ret_sesion_acum"] < 0.0)
        & ind["min_prev_n"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    min_prev_n = ind["min_prev_n"].values
    cond = condicion_entrada.values

    en_posicion = False
    barras_desde_entrada = 0
    stop_nivel = -np.inf

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            salida_por_tiempo = barras_desde_entrada >= hold_bars
            salida_por_stop = low[i] < stop_nivel
            if salida_por_tiempo or salida_por_stop:
                exits.iloc[i] = True
                en_posicion = False
                barras_desde_entrada = 0
                stop_nivel = -np.inf
            continue

        if cond[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_desde_entrada = 0
            stop_nivel = min_prev_n[i]

    return entries, exits
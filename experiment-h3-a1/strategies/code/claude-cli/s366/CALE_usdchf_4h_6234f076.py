import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "ult_barras": (3, 20, "int"),
    "vent_vol": (10, 60, "int"),
    "percentil_vol": (70.0, 97.0, "float"),
    "min_hist": (30, 120, "int"),
}


def indicators(df, dia_objetivo, ult_barras, vent_vol, percentil_vol, min_hist):
    close = df["close"]
    ret = close.pct_change()

    retorno_acum = close.pct_change(ult_barras)

    vol_realizada = ret.rolling(vent_vol).std()

    pct_rank = vol_realizada.expanding(min_periods=min_hist).apply(
        lambda x: (x < x[-1]).mean() * 100.0, raw=True
    )

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["retorno_acum"] = retorno_acum
    out["vol_realizada"] = vol_realizada
    out["pct_rank_vol"] = pct_rank
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df, dia_objetivo, ult_barras, vent_vol, percentil_vol, min_hist):
    ind = indicators(df, dia_objetivo, ult_barras, vent_vol, percentil_vol, min_hist)

    dia_semana = ind["dia_semana"]
    es_dia_objetivo = dia_semana == dia_objetivo

    dia_anterior = dia_semana.shift(1)
    dia_siguiente = dia_semana.shift(-1)
    es_entrada_valida = False

    cambia_a_objetivo = (dia_semana != dia_objetivo) & (dia_siguiente == dia_objetivo)

    condicion_debilidad = ind["retorno_acum"] < 0
    condicion_vol_baja = ind["pct_rank_vol"] < percentil_vol

    entries = cambia_a_objetivo & condicion_debilidad & condicion_vol_baja
    entries = entries.fillna(False)

    es_ultima_barra_objetivo = (dia_semana == dia_objetivo) & (dia_siguiente != dia_objetivo)
    exits = es_ultima_barra_objetivo.fillna(False)

    return entries, exits
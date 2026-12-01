import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (10, 15, "int"),
    "hora_fin": (15, 20, "int"),
    "calma_mult": (0.5, 4.0, "float"),
}


def indicators(df, hora_inicio, hora_fin, calma_mult):
    close = df["close"]

    ret_24h = close.pct_change(24)
    vol_20d = ret_24h.rolling(480, min_periods=480).std()

    hora = pd.Series(df.index.hour, index=df.index)
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_24h"] = ret_24h
    out["vol_20d"] = vol_20d
    out["ratio_calma"] = ret_24h.abs() / vol_20d
    out["hora"] = hora
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df, hora_inicio, hora_fin, calma_mult):
    ind = indicators(df, hora_inicio, hora_fin, calma_mult)

    hora = ind["hora"]
    dia_semana = ind["dia_semana"]
    es_habil = dia_semana <= 4

    hora_entrada = (hora_inicio - 1) % 24
    condicion_calma = ind["ratio_calma"] <= calma_mult
    condicion_calma = condicion_calma.fillna(False)

    entries = (hora == hora_entrada) & es_habil & condicion_calma
    exits = (hora == hora_fin) & es_habil

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
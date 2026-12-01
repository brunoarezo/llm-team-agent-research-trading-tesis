import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "hora_entrada": (10, 20, "int"), # hora de la barra de entrada
    "lookback": (5, 40, "int"),      # barras para el retorno acumulado previo
    "hold_bars": (4, 48, "int"),     # barras en la posición
}


def indicators(df, dow_entry, hora_entrada, lookback, hold_bars):
    close = df["close"]

    # Retorno acumulado causal sobre las ultimas `lookback` barras cerradas
    # (close actual vs close de hace `lookback` barras: no usa datos futuros).
    ret_cum = close.pct_change(lookback)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_cum"] = ret_cum
    out["dow"] = dow
    out["hora"] = hora
    return out


def generate_signals(df, dow_entry, hora_entrada, lookback, hold_bars):
    ind = indicators(df, dow_entry, hora_entrada, lookback, hold_bars)

    ret_cum = ind["ret_cum"]
    dow = ind["dow"]
    hora = ind["hora"]

    es_dia = dow == dow_entry
    es_hora = hora == hora_entrada
    tramo_descontado = ret_cum < 0

    entries = (es_dia & es_hora & tramo_descontado).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: hold_bars barras despues de cada entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_funding": (0, 23, "int"),
    "mom_lookback": (12, 96, "int"),
    "mom_min": (0.002, 0.03, "float"),
    "caida_min": (0.001, 0.01, "float"),
    "salida_barras": (1, 12, "int"),
}


def indicators(df, hora_funding, mom_lookback, mom_min, caida_min, salida_barras):
    close = df["close"]
    open_ = df["open"]

    mom = close.pct_change(mom_lookback)
    bar_drop = (close - open_) / open_

    hora = df.index.hour
    es_hora_funding = pd.Series(hora == int(round(hora_funding)), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = mom
    out["bar_drop"] = bar_drop
    out["es_hora_funding"] = es_hora_funding.astype(float)
    return out


def generate_signals(df, hora_funding, mom_lookback, mom_min, caida_min, salida_barras):
    ind = indicators(df, hora_funding, mom_lookback, mom_min, caida_min, salida_barras)

    momentum = ind["momentum"]
    bar_drop = ind["bar_drop"]
    es_hora_funding = ind["es_hora_funding"] > 0.5

    cond_momentum = momentum >= mom_min
    cond_caida = bar_drop <= -caida_min

    entries = (es_hora_funding & cond_momentum & cond_caida).fillna(False)

    salida_barras = int(round(salida_barras))
    exits = entries.shift(salida_barras).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
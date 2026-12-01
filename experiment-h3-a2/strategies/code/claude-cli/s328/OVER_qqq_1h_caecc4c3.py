import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.0, 3.0, "float"),
}


def indicators(df, atr_n, rango_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_prev = tr.rolling(atr_n).mean().shift(1)
    bar_range = high - low
    limite = atr_prev * rango_mult

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["limite"] = limite
    out["hora"] = df.index.hour
    return out


def generate_signals(df, atr_n, rango_mult):
    ind = indicators(df, atr_n, rango_mult)

    hora = df.index.hour
    fecha = pd.Series(df.index.date, index=df.index)

    fecha_siguiente = fecha.shift(-1)
    es_ultima_barra_sesion = (fecha_siguiente != fecha) & fecha_siguiente.notna()

    fecha_anterior = fecha.shift(1)
    es_primera_barra_sesion = (fecha_anterior != fecha) & fecha_anterior.notna()

    no_expansion = ind["bar_range"] <= ind["limite"]
    atr_valido = ind["atr_prev"].notna()

    entries = es_ultima_barra_sesion & no_expansion & atr_valido
    exits = es_primera_barra_sesion

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
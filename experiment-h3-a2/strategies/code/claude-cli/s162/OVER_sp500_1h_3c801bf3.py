import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ratio_tics": (1.0, 3.0, "float"),
    "rango_max": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hora_cierre": (13, 21, "int"),
    "hora_salida": (5, 12, "int"),
}


def indicators(df, ratio_tics, rango_max, atr_n, hora_cierre, hora_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    dia = df.index.normalize()
    # Media expandida de volumen dentro de la propia jornada: en cada barra
    # solo usa esa barra y las anteriores del mismo día, nunca futuras.
    vol_avg_dia = volume.groupby(dia).transform(lambda s: s.expanding().mean())

    rango = high - low
    vol_ratio = volume / vol_avg_dia
    rango_ratio = rango / atr

    hora = df.index.hour
    es_barra_cierre = pd.Series(hora == hora_cierre, index=df.index)
    es_barra_salida = pd.Series(hora == hora_salida, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "rango": rango,
            "rango_ratio": rango_ratio,
            "vol_avg_dia": vol_avg_dia,
            "vol_ratio": vol_ratio,
            "es_barra_cierre": es_barra_cierre,
            "es_barra_salida": es_barra_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ratio_tics, rango_max, atr_n, hora_cierre, hora_salida):
    ind = indicators(df, ratio_tics, rango_max, atr_n, hora_cierre, hora_salida)

    # Entrada: última barra de contado de la jornada, con expansión de tics
    # (volumen muy por encima de la media del día) y sin rango excesivo
    # (para descartar choques de noticias).
    entries = (
        ind["es_barra_cierre"]
        & (ind["vol_ratio"] > ratio_tics)
        & (ind["rango_ratio"] <= rango_max)
    ).fillna(False)

    # Salida: barra de reapertura de contado de la jornada siguiente,
    # puramente por tiempo, sin objetivo ni stop.
    exits = ind["es_barra_salida"].fillna(False)

    return entries, exits
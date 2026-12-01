import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (20, 100, "int"),
    "k": (1.0, 3.0, "float"),
    "h": (4, 40, "int"),
}


def indicators(df, N, k, h):
    close = df["close"]
    low = df["low"]

    media = close.rolling(N, min_periods=N).mean()
    desvio = close.rolling(N, min_periods=N).std(ddof=0)

    banda_inferior = media - k * desvio
    banda_abandono = media - 2 * k * desvio

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desvio"] = desvio
    out["banda_inferior"] = banda_inferior
    out["banda_abandono"] = banda_abandono
    out["low"] = low
    out["close"] = close

    return out


def generate_signals(df, N, k, h):
    ind = indicators(df, N, k, h)

    close = df["close"]
    low = df["low"]

    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    banda_abandono = ind["banda_abandono"]

    valido = media.notna() & banda_inferior.notna()

    hora_no_medianoche = pd.Series(True, index=df.index)
    try:
        hora_no_medianoche = df.index.hour != 0
        hora_no_medianoche = pd.Series(hora_no_medianoche, index=df.index)
    except AttributeError:
        pass

    perforacion = low < banda_inferior
    recuperacion = close > banda_inferior

    entry_signal = perforacion & recuperacion & valido & hora_no_medianoche

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            c = close.iloc[i]
            m = media.iloc[i]
            ab = banda_abandono.iloc[i]

            vuelta_media = (not pd.isna(m)) and (c >= m)
            abandono = (not pd.isna(ab)) and (c < ab)
            tiempo_limite = (i - entry_idx) >= h

            if vuelta_media or abandono or tiempo_limite:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits
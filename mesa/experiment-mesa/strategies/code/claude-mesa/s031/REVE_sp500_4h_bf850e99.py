import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (5, 25, "int"),
    "h": (4, 18, "int"),
    "tgt": (1.0, 4.0, "float"),
}


def indicators(df, w, h, tgt):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (prev_close - low).abs(),
    ], axis=1).max(axis=1)

    # Ventana de las w barras ya cerradas, SIN incluir la barra actual.
    suelo = low.shift(1).rolling(window=w, min_periods=w).min()
    trm = tr.shift(1).rolling(window=w, min_periods=w).mean()

    recuperacion = close - low
    recuperacion_relativa = recuperacion / trm

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["suelo"] = suelo
    out["trm"] = trm
    out["recuperacion"] = recuperacion
    out["recuperacion_relativa"] = recuperacion_relativa
    out["nuevo_minimo"] = low < suelo
    return out


def generate_signals(df, w, h, tgt):
    ind = indicators(df, w, h, tgt)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    nuevo_minimo = ind["nuevo_minimo"]
    recuperacion_ok = ind["recuperacion"] >= 0.5 * ind["trm"]

    es_barra_00 = pd.Series(df.index.hour == 0, index=df.index)

    condicion_entrada = (
        nuevo_minimo
        & recuperacion_ok
        & ~es_barra_00
        & ind["suelo"].notna()
        & ind["trm"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    objetivo = None

    for i in range(n):
        if not in_position:
            if condicion_entrada.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                objetivo = entry_price + tgt * ind["trm"].iloc[i]
        else:
            barras_transcurridas = i - entry_idx
            alcanzo_objetivo = close.iloc[i] >= objetivo
            alcanzo_tiempo = barras_transcurridas >= h

            if alcanzo_objetivo or alcanzo_tiempo:
                if es_barra_00.iloc[i]:
                    # Se posterga la salida: no se marca aqui, se espera
                    # a que la condicion siga cumplida y la barra ya no
                    # sea la de las 00:00 (p.ej. la siguiente, 04:00).
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
                objetivo = None

    return entries, exits
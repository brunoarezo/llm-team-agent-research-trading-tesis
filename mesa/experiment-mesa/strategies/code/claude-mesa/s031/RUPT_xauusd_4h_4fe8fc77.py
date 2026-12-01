import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (5, 15, "int"),
    "c": (0.2, 1.0, "float"),
    "h": (4, 14, "int"),
    "tgt": (1.0, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, w, c, h, tgt):
    close = df["close"]

    tr = _true_range(df)
    tr_mean = tr.rolling(window=20, min_periods=20).mean()

    # NIVEL = maximo de los cierres del bloque de w barras YA CERRADAS
    # (sin incluir la barra actual): shift(1) antes del rolling.
    nivel = close.shift(1).rolling(window=w, min_periods=w).max()

    umbral_entrada = nivel + c * tr_mean

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_mean"] = tr_mean
    out["nivel"] = nivel
    out["umbral_entrada"] = umbral_entrada
    out["distancia"] = close - umbral_entrada
    return out


def generate_signals(df, w, c, h, tgt):
    ind = indicators(df, w, c, h, tgt)
    close = df["close"]

    nivel = ind["nivel"]
    tr_mean = ind["tr_mean"]
    umbral_entrada = ind["umbral_entrada"]

    # Higiene: excluir la barra de las 00:00 del broker (no se opera, no se arrastra).
    hour = pd.Series(df.index.hour, index=df.index)
    es_medianoche = hour == 0

    cond_valida = nivel.notna() & tr_mean.notna() & (~es_medianoche)

    entries_raw = (close > umbral_entrada) & cond_valida
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    tr_mean_entrada = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    tr_mean_vals = tr_mean.values
    hour_vals = hour.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            objetivo = precio_entrada + tgt * tr_mean_entrada
            salida_por_objetivo = close_vals[i] >= objetivo
            salida_por_tiempo = barras_en_posicion >= h

            if salida_por_objetivo or salida_por_tiempo:
                # Si cae en barra de medianoche, se posterga al cierre de la
                # siguiente barra de las 04:00 (es decir, simplemente no se
                # ejecuta aqui y se intenta de nuevo en la proxima barra,
                # que en 4h sera la de las 04:00).
                if hour_vals[i] == 0:
                    continue
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                tr_mean_entrada = np.nan
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close_vals[i]
                tr_mean_entrada = tr_mean_vals[i]

    return entries, exits
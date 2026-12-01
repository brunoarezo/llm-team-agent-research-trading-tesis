import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (3, 12, "int"),
    "lookback": (20, 120, "int"),
    "umbral_rango": (0.5, 1.2, "float"),
    "hold_bars": (6, 16, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, lookback, umbral_rango, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Mediana histórica del ATR, usando solo barras ya cerradas (shift(1) evita
    # incluir la barra actual en su propia referencia).
    atr_mediana = atr.shift(1).rolling(window=lookback, min_periods=lookback).median()

    hora = df.index.hour
    es_cierre_us = pd.Series(hora == 20, index=df.index)

    contraccion = atr < (atr_mediana * umbral_rango)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_mediana_hist"] = atr_mediana
    out["contraccion_rango"] = contraccion.astype(float)
    out["es_barra_cierre_us"] = es_cierre_us.astype(float)
    return out


def generate_signals(df, atr_n, lookback, umbral_rango, hold_bars, stop_atr):
    ind = indicators(df, atr_n, lookback, umbral_rango, hold_bars, stop_atr)

    hora = df.index.hour
    es_cierre_us = hora == 20

    condicion_entrada = (
        es_cierre_us
        & (ind["contraccion_rango"] == 1.0)
        & ind["atr"].notna()
        & ind["atr_mediana_hist"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entrada_idx = np.flatnonzero(condicion_entrada.to_numpy())
    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    atr_referencia = np.nan
    idx_salida_programada = -1

    entrada_set = set(entrada_idx.tolist())

    for i in range(n):
        if not en_posicion:
            if i in entrada_set:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close[i]
                atr_referencia = atr_vals[i]
                idx_salida_programada = min(i + hold_bars, n - 1)
        else:
            barras_en_posicion += 1
            stop_nivel = precio_entrada - stop_atr * atr_referencia
            toco_stop = (not np.isnan(atr_referencia)) and (close[i] < stop_nivel)
            fin_hold = i >= idx_salida_programada

            if toco_stop or fin_hold:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                atr_referencia = np.nan
                idx_salida_programada = -1

    if en_posicion:
        exits.iloc[n - 1] = True

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "n_prev": (2, 10, "int"),
    "umbral_prev": (0.5, 3.0, "float"),
    "lookback": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, n_prev, umbral_prev, lookback, hold_bars):
    close = df["close"]

    ret1 = close.pct_change()

    # Retorno acumulado de las últimas n_prev barras, ya cerradas antes de
    # la barra actual (usa shift(1) para no incluir la barra en curso).
    ret_prev = (close.shift(1) / close.shift(1 + n_prev) - 1.0)

    # Desviación estándar de los retornos de 1 barra sobre una ventana
    # lookback, también desplazada para no usar la barra en curso.
    vol_prev = ret1.shift(1).rolling(window=lookback, min_periods=lookback).std()

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["ret_prev"] = ret_prev
    out["vol_prev"] = vol_prev
    out["umbral_dinamico"] = umbral_prev * vol_prev
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    return out


def generate_signals(df, hora_entrada, n_prev, umbral_prev, lookback, hold_bars):
    ind = indicators(df, hora_entrada, n_prev, umbral_prev, lookback, hold_bars)

    no_sobrecalentado = ind["ret_prev"] < ind["umbral_dinamico"]
    datos_validos = ind["ret_prev"].notna() & ind["vol_prev"].notna()

    entries = (ind["es_hora_entrada"].astype(bool)) & no_sobrecalentado & datos_validos
    entries = entries.fillna(False)

    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions.values + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
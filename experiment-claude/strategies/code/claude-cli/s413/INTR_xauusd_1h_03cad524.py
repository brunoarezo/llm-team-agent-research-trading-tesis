import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 11, "int"),
    "n_barras_previas": (2, 8, "int"),
    "umbral_ret": (0.2, 1.5, "float"),
    "ventana_vol": (24, 200, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, n_barras_previas, umbral_ret, ventana_vol, hold_bars):
    close = df["close"]

    # Retornos de barra a barra (usan solo close actual y anterior: no futuro)
    ret = close.pct_change()

    # Retorno acumulado de las n_barras_previas barras CERRADAS previas a la actual.
    # close.shift(1) es el cierre de la barra anterior (ya cerrada en el momento
    # de evaluar la barra actual), por lo que el retorno acumulado hasta esa barra
    # cerrada no usa información futura.
    close_prev = close.shift(1)
    ret_acum_prev = close_prev / close_prev.shift(n_barras_previas) - 1.0

    # Desviación típica de los retornos de barra, calculada sobre ventana_vol
    # barras cerradas (excluyendo la barra actual mediante shift(1)).
    vol = ret.shift(1).rolling(ventana_vol, min_periods=ventana_vol).std()

    # Umbral dinámico de caída
    umbral_dinamico = -umbral_ret * vol

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acum_prev"] = ret_acum_prev
    out["vol"] = vol
    out["umbral_dinamico"] = umbral_dinamico
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    return out


def generate_signals(df, hora_entrada, n_barras_previas, umbral_ret, ventana_vol, hold_bars):
    ind = indicators(df, hora_entrada, n_barras_previas, umbral_ret, ventana_vol, hold_bars)

    cond_caida = ind["ret_acum_prev"] < ind["umbral_dinamico"]
    cond_hora = ind["es_hora_entrada"] > 0.5

    entries = (cond_caida & cond_hora).fillna(False)

    # Salida por tiempo fijo: hold_bars barras después de cada entrada.
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits[j] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits
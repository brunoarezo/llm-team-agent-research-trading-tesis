import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N_c": (5, 30, "int"),        # ventana corta para volatilidad realizada (barras de 2h)
    "mult": (3, 15, "int"),       # N_l = N_c * mult -> ventana larga de referencia
    "h": (1.1, 3.0, "float"),     # umbral de régimen de volatilidad elevada (vol_corta/vol_larga)
    "w": (3, 30, "int"),          # nº de barras hacia atrás donde se busca el pico de régimen alto
    "hold_max": (5, 60, "int"),   # nº máximo de barras en posición
}


def indicators(df, N_c, mult, h, w, hold_max):
    close = df["close"]

    N_l = int(N_c * mult)

    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(N_c).std()
    vol_larga = log_ret.rolling(N_l).std()
    ratio = vol_corta / vol_larga

    sma_L = close.rolling(N_l).mean()

    # Pico del cociente en las w barras ANTERIORES a la actual (sin incluir la actual),
    # para no contaminar la detección de contracción con el propio valor actual.
    ratio_max_prev_w = ratio.shift(1).rolling(w).max()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio"] = ratio
    out["ratio_prev"] = ratio.shift(1)
    out["ratio_max_prev_w"] = ratio_max_prev_w
    out["sma_L"] = sma_L

    return out


def generate_signals(df, N_c, mult, h, w, hold_max):
    ind = indicators(df, N_c, mult, h, w, hold_max)

    close = df["close"]
    ratio = ind["ratio"]
    ratio_prev = ind["ratio_prev"]
    ratio_max_prev_w = ind["ratio_max_prev_w"]
    sma_L = ind["sma_L"]

    # (a) hubo régimen de volatilidad elevada en alguna de las últimas w barras (excluyendo la actual)
    cond_regimen_previo = ratio_max_prev_w > h

    # (b) el cociente actual está por debajo de h y ha caído respecto a la barra anterior
    cond_contraccion = (ratio < h) & (ratio < ratio_prev)

    # (c) estructura alcista de fondo
    cond_tendencia = close > sma_L

    raw_entries = (cond_regimen_previo & cond_contraccion & cond_tendencia).fillna(False)

    # condiciones de salida "de mercado" (sin contar el límite temporal, que depende de la posición)
    exit_nuevo_regimen = ratio > h
    exit_rotura_tendencia = close < sma_L
    raw_exit_signal = (exit_nuevo_regimen | exit_rotura_tendencia).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    raw_entries_vals = raw_entries.values
    raw_exit_vals = raw_exit_signal.values

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if raw_exit_vals[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits
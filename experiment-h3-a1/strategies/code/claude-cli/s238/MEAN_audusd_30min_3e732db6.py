import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k_sd": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "rango_max": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}

# Ventana de mínima liquidez del hueco Sídney-Tokio, en hora UTC de cierre de barra.
_HORA_INI = 21
_VENTANA_H = 3
_EXT_H = 4


def _en_ventana(hour, inicio, largo):
    fin = (inicio + largo) % 24
    if inicio <= fin:
        return (hour >= inicio) & (hour <= fin)
    else:
        return (hour >= inicio) | (hour <= fin)


def indicators(df, n, k_sd, atr_n, rango_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_n = close.rolling(n).mean().shift(1)
    sd_n = close.rolling(n).std().shift(1)

    rango_barra = high - low
    atr = rango_barra.rolling(atr_n).mean().shift(1)

    high4 = high.rolling(4).max().shift(1)
    low4 = low.rolling(4).min().shift(1)
    rango4_atr = (high4 - low4) / atr

    banda_inf = media_n - k_sd * sd_n

    hour = pd.Series(df.index.hour, index=df.index)
    ventana_entrada = _en_ventana(hour, _HORA_INI, _VENTANA_H)
    ventana_maxima = _en_ventana(hour, _HORA_INI, _VENTANA_H + _EXT_H)

    out = pd.DataFrame(index=df.index)
    out["media_n"] = media_n
    out["sd_n"] = sd_n
    out["banda_inf"] = banda_inf
    out["atr"] = atr
    out["rango4_atr"] = rango4_atr
    out["hour"] = hour
    out["ventana_entrada"] = ventana_entrada
    out["ventana_maxima"] = ventana_maxima
    return out


def generate_signals(df, n, k_sd, atr_n, rango_max, hold_max):
    ind = indicators(df, n, k_sd, atr_n, rango_max, hold_max)
    close = df["close"]
    low = df["low"]

    cond_a = ind["ventana_entrada"]
    cond_b = close < ind["banda_inf"]
    cond_c = ind["rango4_atr"] < rango_max
    cond_d = close > low

    entrada_cruda = (cond_a & cond_b & cond_c & cond_d).fillna(False).to_numpy()
    reversion = (close > ind["media_n"]).fillna(False).to_numpy()
    fuera_ventana = (~ind["ventana_maxima"]).fillna(False).to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    en_posicion = False
    barras_en_trade = 0

    for i in range(n_bars):
        if en_posicion:
            barras_en_trade += 1
            if reversion[i] or barras_en_trade > hold_max or fuera_ventana[i]:
                exits[i] = True
                en_posicion = False
                barras_en_trade = 0
                continue

        if (not en_posicion) and entrada_cruda[i]:
            entries[i] = True
            en_posicion = True
            barras_en_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
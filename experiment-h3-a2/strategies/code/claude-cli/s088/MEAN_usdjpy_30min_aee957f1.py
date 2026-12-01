import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.2, 3.0, "float"),
    "n_largo": (60, 250, "int"),
    "h_ini": (0, 18, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, k, n_largo, h_ini, hold_max):
    close = df["close"]

    m = close.rolling(n).mean()
    sd = close.rolling(n).std()
    banda_inf = m - k * sd
    m_largo = close.rolling(n_largo).mean()

    hour = df.index.hour
    h_fin = (h_ini + 6) % 24
    if h_ini <= h_fin:
        en_franja = (hour >= h_ini) & (hour < h_fin)
    else:
        en_franja = (hour >= h_ini) | (hour < h_fin)

    out = pd.DataFrame(index=df.index)
    out["media_corta"] = m
    out["sd_corta"] = sd
    out["banda_inferior"] = banda_inf
    out["media_larga"] = m_largo
    out["en_franja_horaria"] = en_franja.astype(float)
    out["dist_a_banda"] = close - banda_inf

    return out


def generate_signals(df, n, k, n_largo, h_ini, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, n_largo, h_ini, hold_max)

    m = ind["media_corta"]
    banda_inf = ind["banda_inferior"]
    m_largo = ind["media_larga"]
    en_franja = ind["en_franja_horaria"] > 0.5

    cond_sobreventa = close < banda_inf
    cond_tendencia = close > m_largo
    valido = m.notna() & banda_inf.notna() & m_largo.notna()

    entradas_raw = cond_sobreventa & cond_tendencia & en_franja & valido

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    m_vals = m.values
    entradas_vals = entradas_raw.values

    for i in range(len(df)):
        if not en_posicion:
            if entradas_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_media = (not np.isnan(m_vals[i])) and (close_vals[i] >= m_vals[i])
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits
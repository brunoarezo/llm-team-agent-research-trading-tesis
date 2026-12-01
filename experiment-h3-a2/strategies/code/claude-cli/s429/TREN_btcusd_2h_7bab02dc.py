import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_len": (10, 100, "int"),
    "expansion_mult": (0.5, 1.6, "float"),
    "trail_atr": (1.5, 7.0, "float"),
    "atr_len": (7, 60, "int"),
}


def indicators(df, canal_len, expansion_mult, trail_atr, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian con barras CERRADAS (excluye la barra actual)
    canal_max = high.rolling(canal_len).max().shift(1)
    canal_min = low.rolling(canal_len).min().shift(1)

    mediana = (canal_max + canal_min) / 2.0
    ancho = (canal_max - canal_min) / mediana

    ancho_mediana_hist = ancho.rolling(canal_len).median()

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["mediana"] = mediana
    out["ancho"] = ancho
    out["ancho_mediana_hist"] = ancho_mediana_hist
    out["umbral_expansion"] = expansion_mult * ancho_mediana_hist
    out["atr"] = atr
    out["trail_dist"] = trail_atr * atr
    return out


def generate_signals(df, canal_len, expansion_mult, trail_atr, atr_len):
    ind = indicators(df, canal_len, expansion_mult, trail_atr, atr_len)
    close = df["close"]

    sobre_mediana = close > ind["mediana"]
    sobre_mediana_prev = sobre_mediana.shift(1).fillna(False)

    expansion_ok = ind["ancho"] >= ind["umbral_expansion"]

    cond_entrada = sobre_mediana & sobre_mediana_prev & expansion_ok
    cond_entrada = cond_entrada.fillna(False)

    cond_salida_mediana = (close < ind["mediana"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    max_close_en_pos = -np.inf

    close_vals = close.values
    entrada_vals = cond_entrada.values
    salida_mediana_vals = cond_salida_mediana.values
    trail_dist_vals = ind["trail_dist"].values

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                en_posicion = True
                max_close_en_pos = close_vals[i]
                entries[i] = True
        else:
            if close_vals[i] > max_close_en_pos:
                max_close_en_pos = close_vals[i]

            trail_dist = trail_dist_vals[i]
            trail_hit = (
                not np.isnan(trail_dist)
                and (max_close_en_pos - close_vals[i]) >= trail_dist
            )
            salida_mediana = salida_mediana_vals[i]

            if salida_mediana or trail_hit:
                exits[i] = True
                en_posicion = False
                max_close_en_pos = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
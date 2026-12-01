import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "max_rango": (0.6, 1.4, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_ma, k_entrada, max_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma).mean()
    sd = close.rolling(n_ma).std()

    banda_inferior = ma - k_entrada * sd

    hl = (high - low)
    hl_media_previa = hl.shift(1).rolling(n_ma).mean()
    rango_rel = hl / hl_media_previa

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["banda_inferior"] = banda_inferior
    out["rango_rel"] = rango_rel
    return out


def generate_signals(df, n_ma, k_entrada, max_rango, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_entrada, max_rango, hold_max)

    ma = ind["ma"]
    banda_inferior = ind["banda_inferior"]
    rango_rel = ind["rango_rel"]

    cond_desviacion = close < banda_inferior
    cond_contraccion = rango_rel < max_rango

    entradas_raw = (cond_desviacion & cond_contraccion).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ma_vals = ma.values
    entradas_vals = entradas_raw.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ma_i = ma_vals[i]
            retorno_media = (not np.isnan(ma_i)) and (close_vals[i] >= ma_i)
            tiempo_agotado = barras_en_posicion >= hold_max
            if retorno_media or tiempo_agotado:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
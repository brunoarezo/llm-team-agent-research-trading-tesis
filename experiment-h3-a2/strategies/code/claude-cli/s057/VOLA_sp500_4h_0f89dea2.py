import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (2, 5, "int"),
    "exp_atr": (1.1, 2.5, "float"),
    "atr_n": (7, 30, "int"),
    "sma_n": (10, 60, "int"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, n_bajistas, exp_atr, atr_n, sma_n, max_hold):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    bajista = (close < open_).astype(int)
    n_bajistas_consec = bajista.rolling(n_bajistas).sum()

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n).mean().shift(1)
    rango_actual = true_range
    ratio_expansion = rango_actual / atr

    sma = close.rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["ratio_expansion"] = ratio_expansion
    out["n_bajistas_consec"] = n_bajistas_consec
    out["sma"] = sma
    out["close_vs_sma"] = close - sma
    return out


def generate_signals(df, n_bajistas, exp_atr, atr_n, sma_n, max_hold):
    ind = indicators(df, n_bajistas, exp_atr, atr_n, sma_n, max_hold)
    close = df["close"]

    cond_bajistas = ind["n_bajistas_consec"] >= n_bajistas
    cond_expansion = ind["ratio_expansion"] > exp_atr
    cond_bajo_sma = close < ind["sma"]

    señal_entrada_bruta = (cond_bajistas & cond_expansion & cond_bajo_sma).fillna(False)
    señal_salida_media = (close > ind["sma"]).fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index
    entrada_arr = señal_entrada_bruta.values
    salida_media_arr = señal_salida_media.values

    for i in range(len(idx)):
        if not en_posicion:
            if entrada_arr[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= max_hold:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas
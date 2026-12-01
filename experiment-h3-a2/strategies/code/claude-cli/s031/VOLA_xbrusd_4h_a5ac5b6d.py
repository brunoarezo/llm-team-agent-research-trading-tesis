import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_largo": (30, 150, "int"),
    "k_vol": (0.8, 2.2, "float"),
    "n_caida": (2, 12, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
}

MAX_BARRAS = 30  # tope fijo de barras en posición (~5 dias en 4h)


def indicators(df, n_atr, n_largo, k_vol, n_caida, umbral_caida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(n_atr, min_periods=n_atr).mean()
    atr_base = atr.rolling(n_largo, min_periods=n_largo).mean()
    atr_rel = atr / atr_base

    retorno_acum = close / close.shift(n_caida) - 1.0
    media_n_caida = close.rolling(n_caida, min_periods=n_caida).mean()
    low_prev = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_base"] = atr_base
    out["atr_rel"] = atr_rel
    out["retorno_acum"] = retorno_acum
    out["media_n_caida"] = media_n_caida
    out["low_prev"] = low_prev
    return out


def generate_signals(df, n_atr, n_largo, k_vol, n_caida, umbral_caida):
    ind = indicators(df, n_atr, n_largo, k_vol, n_caida, umbral_caida)
    close = df["close"]

    vol_expandida = ind["atr_rel"] >= k_vol
    caida_persistente = ind["retorno_acum"] < -umbral_caida
    estabilizacion = close > ind["low_prev"]

    entrada_cruda = (vol_expandida & caida_persistente & estabilizacion).fillna(False)

    salida_recupera = (close > ind["media_n_caida"]).fillna(False)
    salida_vol_normal = (ind["atr_rel"] < 1.0).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = entrada_cruda.to_numpy()
    salida_recupera_arr = salida_recupera.to_numpy()
    salida_vol_arr = salida_vol_normal.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_recupera_arr[i] or salida_vol_arr[i] or barras_en_posicion >= MAX_BARRAS:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
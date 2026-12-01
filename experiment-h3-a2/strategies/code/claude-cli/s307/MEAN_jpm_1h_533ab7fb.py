import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 15, "int"),
    "atr_n": (5, 30, "int"),
    "z": (1.0, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_barras, atr_n, z, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    close_n_ago = close.shift(n_barras)
    ret_n = (close - close_n_ago) / close_n_ago

    atr_scale = atr.shift(1) / close.shift(1)
    umbral_caida = -z * atr_scale

    sma_atr_n = close.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["atr_scale"] = atr_scale
    out["umbral_caida"] = umbral_caida
    out["sma_atr_n"] = sma_atr_n
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, n_barras, atr_n, z, hold_max):
    ind = indicators(df, n_barras, atr_n, z, hold_max)

    close = df["close"]
    low = df["low"]

    desplome = ind["ret_n"] < ind["umbral_caida"]
    rechazo = close > low
    entradas = (desplome & rechazo).fillna(False)

    sma_atr_n = ind["sma_atr_n"]

    n = len(df)
    dia = df.index.normalize() if hasattr(df.index, "normalize") else None

    salidas = pd.Series(False, index=df.index)

    entradas_idx = np.flatnonzero(entradas.to_numpy())
    en_posicion = False
    fin_espera = -1
    idx_entrada = -1

    close_vals = close.to_numpy()
    sma_vals = sma_atr_n.to_numpy()

    entradas_arr = entradas.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                en_posicion = True
                idx_entrada = i
                fin_espera = min(i + hold_max, n - 1)
        else:
            recupera_media = (
                not np.isnan(sma_vals[i]) and close_vals[i] >= sma_vals[i]
            )
            fin_sesion = dia is not None and (
                i == n - 1 or dia[i] != dia[i + 1]
            )
            tiempo_agotado = i >= fin_espera

            salir = recupera_media or tiempo_agotado or fin_sesion

            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                idx_entrada = -1
                fin_espera = -1

    return entradas, salidas
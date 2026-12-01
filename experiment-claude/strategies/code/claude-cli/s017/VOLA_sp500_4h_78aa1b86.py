import pandas as pd
import numpy as np

PARAM_SPACE = {
    "V": (5, 30, "int"),
    "W": (50, 250, "int"),
    "q": (0.60, 0.90, "float"),
    "q2": (0.20, 0.55, "float"),
    "H": (2, 12, "int"),
}


def indicators(df, V, W, q, q2, H):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    vol_real = log_ret.rolling(window=V, min_periods=V).std()

    vol_percentil = vol_real.rolling(window=W, min_periods=W).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True
    )

    rango = df["high"] - df["low"]
    rango_prev = rango.shift(1)
    barra_alcista = close > df["open"]
    rango_menor = rango < rango_prev
    normalizando = (barra_alcista | rango_menor).astype(float)

    out = pd.DataFrame(index=df.index)
    out["vol_real"] = vol_real
    out["vol_percentil"] = vol_percentil
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["normalizando"] = normalizando
    return out


def generate_signals(df, V, W, q, q2, H):
    ind = indicators(df, V, W, q, q2, H)

    vol_percentil = ind["vol_percentil"]
    normalizando = ind["normalizando"] > 0

    cond_entrada_barra_cerrada = (vol_percentil > q) & normalizando

    entradas = cond_entrada_barra_cerrada.shift(1).fillna(False).astype(bool)

    salida_por_hold = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entradas.to_numpy())
    n = len(df)
    for i in entry_idx:
        salida_i = i + H
        if salida_i < n:
            salida_por_hold.iloc[salida_i] = True

    cond_vol_baja_cerrada = vol_percentil < q2
    salida_por_normalizacion = cond_vol_baja_cerrada.shift(1).fillna(False).astype(bool)

    en_posicion = False
    barras_en_posicion = 0
    salidas = pd.Series(False, index=df.index)

    entradas_arr = entradas.to_numpy()
    salida_norm_arr = salida_por_normalizacion.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if barras_en_posicion >= H or salida_norm_arr[i]:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue
        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas
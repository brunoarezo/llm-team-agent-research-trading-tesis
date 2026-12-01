import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rapida_n": (5, 30, "int"),
    "lenta_n": (20, 100, "int"),
    "vol_n": (10, 40, "int"),
    "vol_pct": (0.2, 0.6, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, rapida_n, lenta_n, vol_n, vol_pct, hold_max):
    close = df["close"]

    sma_rapida = close.rolling(rapida_n).mean()
    sma_lenta = close.rolling(lenta_n).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_n).std()

    # percentil móvil (solo usa historia pasada, ventana de 500 lecturas)
    vol_umbral = vol.rolling(500, min_periods=vol_n).quantile(vol_pct)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["vol"] = vol
    out["vol_umbral"] = vol_umbral
    out["diff_sma"] = sma_rapida - sma_lenta
    return out


def generate_signals(df, rapida_n, lenta_n, vol_n, vol_pct, hold_max):
    ind = indicators(df, rapida_n, lenta_n, vol_n, vol_pct, hold_max)

    diff = ind["diff_sma"]
    diff_prev = diff.shift(1)

    cruce_arriba = (diff > 0) & (diff_prev <= 0)
    cruce_abajo = (diff < 0) & (diff_prev >= 0)

    filtro_vol = ind["vol"] < ind["vol_umbral"]

    entradas_base = cruce_arriba & filtro_vol
    entradas_base = entradas_base.fillna(False)

    salidas_cruce = cruce_abajo.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_base.to_numpy()
    salidas_cruce_arr = salidas_cruce.to_numpy()
    entradas_out = np.zeros(n, dtype=bool)
    salidas_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salidas_cruce_arr[i] or barras_en_posicion >= hold_max:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas
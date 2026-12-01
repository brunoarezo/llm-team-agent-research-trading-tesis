import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_atr": (1.2, 3.5, "float"),
    "n_largo": (20, 100, "int"),
    "tercio": (0.2, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, mult_atr, n_largo, tercio, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    sma_largo = df["close"].rolling(n_largo, min_periods=n_largo).mean()

    rango_barra = df["high"] - df["low"]
    rango_barra_safe = rango_barra.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_barra_safe

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["sma_largo"] = sma_largo
    out["pos_cierre"] = pos_cierre
    out["ratio_tr_atr"] = tr / atr
    return out


def generate_signals(df, n_atr, mult_atr, n_largo, tercio, hold_max):
    ind = indicators(df, n_atr, mult_atr, n_largo, tercio, hold_max)

    tr = ind["tr"]
    atr = ind["atr"]
    sma_largo = ind["sma_largo"]
    pos_cierre = ind["pos_cierre"]

    pico_rango = tr > (mult_atr * atr)
    panico_vendedor = pos_cierre <= tercio
    tendencia_alcista = df["close"] > sma_largo

    entradas = (pico_rango & panico_vendedor & tendencia_alcista).fillna(False)

    contraccion = (tr < atr).fillna(False)

    n = len(df)
    entradas_arr = entradas.to_numpy()
    contraccion_arr = contraccion.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if contraccion_arr[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entradas_arr[i] and not salidas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas
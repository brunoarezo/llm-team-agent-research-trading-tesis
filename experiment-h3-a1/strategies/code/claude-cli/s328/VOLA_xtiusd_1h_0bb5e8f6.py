import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_hist": (50, 300, "int"),
    "pct_compresion": (0.05, 0.40, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, n_canal, n_hist, pct_compresion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.rolling(n_canal).max()
    canal_min = low.rolling(n_canal).min()
    ancho_canal = (canal_max - canal_min) / close

    ancho_prev = ancho_canal.shift(1)

    percentil_rank = ancho_prev.rolling(n_hist).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    canal_max_prev = canal_max.shift(1)
    canal_min_prev = canal_min.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ancho_canal"] = ancho_canal
    out["ancho_prev"] = ancho_prev
    out["percentil_rank"] = percentil_rank
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_prev"] = canal_min_prev

    return out


def generate_signals(df, n_canal, n_hist, pct_compresion, hold_max):
    close = df["close"]

    ind = indicators(df, n_canal, n_hist, pct_compresion, hold_max)

    compresion = ind["percentil_rank"] <= pct_compresion
    ruptura = close > ind["canal_max_prev"]

    entradas = (compresion & ruptura).fillna(False)

    salida_rango = (close < ind["canal_min_prev"]).fillna(False)

    entradas_np = entradas.to_numpy()
    salida_rango_np = salida_rango.to_numpy()
    n = len(close)
    salidas_np = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_rango_np[i] or barras_en_posicion >= hold_max:
                salidas_np[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entradas_np[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_np, index=df.index)

    return entradas, salidas
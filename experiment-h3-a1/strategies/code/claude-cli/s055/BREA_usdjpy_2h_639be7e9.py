import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (15, 70, "int"),
    "n_trail": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "contraccion_mult": (0.5, 1.3, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_break, n_trail, atr_n, contraccion_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_media_100 = atr.rolling(100, min_periods=100).mean()

    # niveles calculados EXCLUYENDO la barra en curso (shift(1) antes del rolling)
    max_n_break = high.shift(1).rolling(n_break, min_periods=n_break).max()
    min_n_trail = low.shift(1).rolling(n_trail, min_periods=n_trail).min()

    umbral_contraccion = contraccion_mult * atr_media_100

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_media_100"] = atr_media_100
    out["umbral_contraccion"] = umbral_contraccion
    out["max_n_break"] = max_n_break
    out["min_n_trail"] = min_n_trail
    out["rango_contraido"] = atr.shift(1) < umbral_contraccion.shift(1)
    return out


def generate_signals(df, n_break, n_trail, atr_n, contraccion_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n_break, n_trail, atr_n, contraccion_mult, hold_max)

    ruptura = close > ind["max_n_break"]
    contraccion_previa = ind["rango_contraido"]

    entradas_candidatas = (ruptura & contraccion_previa).fillna(False)
    salida_trailing_candidata = (close < ind["min_n_trail"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_candidatas.to_numpy()
    salidas_arr = salida_trailing_candidata.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salidas_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
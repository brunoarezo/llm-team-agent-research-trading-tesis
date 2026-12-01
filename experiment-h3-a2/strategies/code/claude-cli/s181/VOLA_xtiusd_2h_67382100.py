import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_compresion": (5, 30, "int"),
    "pct_compresion": (0.2, 0.6, "float"),
    "lookback": (30, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_compresion, pct_compresion, lookback, hold_max):
    n_compresion = int(n_compresion)
    lookback = int(lookback)
    hold_max = int(hold_max)

    rango = df["high"] - df["low"]
    rango_medio = rango.rolling(n_compresion).mean()

    pct_rank = rango_medio.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    max_prev = df["close"].rolling(n_compresion).max().shift(1)
    ma_salida = df["close"].rolling(n_compresion).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_medio"] = rango_medio
    out["pct_rank"] = pct_rank
    out["max_prev"] = max_prev
    out["ma_salida"] = ma_salida
    return out


def generate_signals(df, n_compresion, pct_compresion, lookback, hold_max):
    ind = indicators(df, n_compresion, pct_compresion, lookback, hold_max)

    comprimido = ind["pct_rank"] <= pct_compresion
    ruptura = df["close"] > ind["max_prev"]

    entries = (comprimido & ruptura).fillna(False)

    salida_ma = df["close"] < ind["ma_salida"]
    salida_ma = salida_ma.fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    salida_ma_arr = salida_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_pos += 1
            if salida_ma_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
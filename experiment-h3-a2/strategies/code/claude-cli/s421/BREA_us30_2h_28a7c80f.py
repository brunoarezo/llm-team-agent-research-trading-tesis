import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (20, 150, "int"),
    "ventana_pct": (50, 450, "int"),
    "pct_compresion": (0.1, 0.6, "float"),
    "ma_salida": (10, 100, "int"),
    "hold_max": (8, 100, "int"),
}


def indicators(df, canal_len, ventana_pct, pct_compresion, ma_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max_prev = high.rolling(canal_len).max().shift(1)
    canal_min_prev = low.rolling(canal_len).min().shift(1)
    amplitud = (canal_max_prev - canal_min_prev) / close.shift(1)

    percentil_amplitud = amplitud.rolling(ventana_pct).rank(pct=True)

    ma_salida_serie = close.rolling(ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_prev"] = canal_min_prev
    out["amplitud"] = amplitud
    out["percentil_amplitud"] = percentil_amplitud
    out["ma_salida"] = ma_salida_serie
    return out


def generate_signals(df, canal_len, ventana_pct, pct_compresion, ma_salida, hold_max):
    ind = indicators(df, canal_len, ventana_pct, pct_compresion, ma_salida, hold_max)
    close = df["close"]

    ruptura = close > ind["canal_max_prev"]
    compresion = ind["percentil_amplitud"] <= pct_compresion

    entries = (ruptura & compresion).fillna(False)

    salida_ma = (close < ind["ma_salida"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.values
    salida_ma_arr = salida_ma.values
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
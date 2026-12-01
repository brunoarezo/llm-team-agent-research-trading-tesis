import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_banda": (20, 150, "int"),
    "k_banda": (1.25, 3.0, "float"),
    "ratio_atr": (0.7, 1.6, "float"),
    "hold_max": (6, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, ventana_banda, k_banda, ratio_atr, hold_max):
    close = df["close"]

    ma = close.rolling(ventana_banda, min_periods=ventana_banda).mean()
    sd = close.rolling(ventana_banda, min_periods=ventana_banda).std(ddof=0)
    banda_inferior = ma - k_banda * sd

    tr = _true_range(df)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_mediana = atr.rolling(ventana_banda, min_periods=ventana_banda).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["banda_inferior"] = banda_inferior
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["atr_ratio_actual"] = atr / atr_mediana
    out["ratio_atr_umbral"] = ratio_atr
    out["hold_max"] = hold_max
    return out


def generate_signals(df, ventana_banda, k_banda, ratio_atr, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_banda, k_banda, ratio_atr, hold_max)

    ma = ind["ma"]
    banda_inferior = ind["banda_inferior"]
    atr = ind["atr"]
    atr_mediana = ind["atr_mediana"]

    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    banda_inferior_prev = banda_inferior.shift(1)
    atr_prev = atr.shift(1)
    atr_mediana_prev = atr_mediana.shift(1)

    condicion_sobreventa = close_prev < banda_inferior_prev
    condicion_no_expansion = atr_prev <= (ratio_atr * atr_mediana_prev)

    entries = (condicion_sobreventa & condicion_no_expansion).fillna(False)

    salida_reversion = close > ma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    salida_reversion_arr = salida_reversion.to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    idx_entrada_actual = -1

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_reversion_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "compress_ratio": (0.3, 0.9, "float"),
    "break_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, compress_ratio, break_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range clásico, usando solo el cierre de la barra anterior.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_corto = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_largo = tr.rolling(window=atr_n * 5, min_periods=atr_n * 5).mean()

    atr_ratio = atr_corto / atr_largo
    compresion = atr_ratio < compress_ratio

    # Niveles de ruptura calculados con datos hasta la barra anterior
    # (shift(1) antes del rolling), para no mirar la barra actual.
    nivel_superior = high.shift(1).rolling(window=break_n, min_periods=break_n).max()
    nivel_inferior = low.shift(1).rolling(window=break_n, min_periods=break_n).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["atr_ratio"] = atr_ratio
    out["compresion"] = compresion.astype(bool)
    out["nivel_superior"] = nivel_superior
    out["nivel_inferior"] = nivel_inferior
    return out


def generate_signals(df, atr_n, compress_ratio, break_n, hold_max):
    ind = indicators(df, atr_n, compress_ratio, break_n, hold_max)
    close = df["close"]

    # La compresión debe estar activa en la barra ANTERIOR a la ruptura.
    compresion_prev = ind["compresion"].shift(1).fillna(False).astype(bool)

    entrada_cruda = (compresion_prev & (close > ind["nivel_superior"])).fillna(False).astype(bool)
    salida_nivel = (close < ind["nivel_inferior"]).fillna(False).astype(bool)

    entrada_vals = entrada_cruda.to_numpy()
    salida_vals = salida_nivel.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_desde_entrada = 0

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            if salida_vals[i] or barras_desde_entrada >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_desde_entrada = 0
        else:
            if entrada_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_desde_entrada = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
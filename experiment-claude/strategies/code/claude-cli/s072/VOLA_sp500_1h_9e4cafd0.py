import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corto": (4, 15, "int"),
    "n_largo": (30, 100, "int"),
    "ratio_umbral": (0.35, 0.85, "float"),
    "n_tendencia": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_corto, n_largo, ratio_umbral, n_tendencia, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_corto = log_ret.rolling(window=n_corto, min_periods=n_corto).std()
    rv_largo = log_ret.rolling(window=n_largo, min_periods=n_largo).std()

    ratio_rv = rv_corto / rv_largo

    ma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_corto"] = rv_corto
    out["rv_largo"] = rv_largo
    out["ratio_rv"] = ratio_rv
    out["ma_tendencia"] = ma_tendencia
    return out


def generate_signals(df, n_corto, n_largo, ratio_umbral, n_tendencia, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_umbral, n_tendencia, hold_max)
    close = df["close"]

    ratio_rv = ind["ratio_rv"]
    ma_tendencia = ind["ma_tendencia"]

    contraccion = ratio_rv <= ratio_umbral
    tendencia_ok = close > ma_tendencia

    entry_signal = contraccion & tendencia_ok
    expansion = ratio_rv >= 1.0

    valid = ratio_rv.notna() & ma_tendencia.notna()
    entry_signal = entry_signal & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entry_arr = entry_signal.to_numpy()
    expansion_arr = expansion.fillna(False).to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not en_posicion:
            if entry_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if expansion_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (15, 60, "int"),
    "ratio_compresion": (0.4, 0.9, "float"),
    "n_canal": (10, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, n_corto, n_largo, ratio_compresion, n_canal, hold_max):
    atr_corto = _atr(df, n_corto)
    atr_largo = _atr(df, n_largo)
    atr_ratio = atr_corto / atr_largo

    canal_high = df["high"].shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    canal_low = df["low"].shift(1).rolling(window=n_canal, min_periods=n_canal).min()

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["atr_ratio"] = atr_ratio
    out["canal_high"] = canal_high
    out["canal_low"] = canal_low
    return out


def generate_signals(df, n_corto, n_largo, ratio_compresion, n_canal, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_compresion, n_canal, hold_max)

    compresion = ind["atr_ratio"] < ratio_compresion
    ruptura_alcista = df["close"] > ind["canal_high"]

    entries_raw = (compresion & ruptura_alcista).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close = df["close"].values
    canal_low_vals = ind["canal_low"].values
    atr_ratio_vals = ind["atr_ratio"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ruptura_fallida = (
                not np.isnan(canal_low_vals[i]) and close[i] < canal_low_vals[i]
            )
            expansion_completa = (
                not np.isnan(atr_ratio_vals[i]) and atr_ratio_vals[i] > 1.0
            )
            tiempo_agotado = bars_in_trade >= hold_max

            if ruptura_fallida or expansion_completa or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
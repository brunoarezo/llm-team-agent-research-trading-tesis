import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 6, "int"),
    "umbral_atr": (0.5, 3.0, "float"),
    "atr_lookback": (10, 80, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, n_barras, umbral_atr, atr_lookback, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_lookback).mean()

    sma = close.rolling(atr_lookback).mean()
    std = close.rolling(atr_lookback).std()
    banda_inferior = sma - 2.0 * std

    descenso_estricto = pd.Series(True, index=df.index)
    for i in range(1, n_barras):
        descenso_estricto = descenso_estricto & (close.shift(i - 1) < close.shift(i))

    close_hace_n = close.shift(n_barras - 1)
    caida_total = close_hace_n - close

    caida_en_atr = caida_total / atr.replace(0, np.nan)

    max_previo = close.shift(1).rolling(n_barras).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["banda_inferior"] = banda_inferior
    out["descenso_estricto"] = descenso_estricto.astype(float)
    out["caida_total"] = caida_total
    out["caida_en_atr"] = caida_en_atr
    out["max_previo"] = max_previo
    return out


def generate_signals(df, n_barras, umbral_atr, atr_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, n_barras, umbral_atr, atr_lookback, hold_max)

    condicion_descenso = ind["descenso_estricto"] > 0.5
    condicion_magnitud = ind["caida_en_atr"] >= umbral_atr
    condicion_banda = close < ind["banda_inferior"]

    valido = (
        ind["atr"].notna()
        & ind["banda_inferior"].notna()
        & ind["caida_en_atr"].notna()
        & ind["max_previo"].notna()
    )

    entries = condicion_descenso & condicion_magnitud & condicion_banda & valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entries.to_numpy())
    max_previo_arr = ind["max_previo"].to_numpy()
    close_arr = close.to_numpy()

    for i in idx_entradas:
        objetivo = max_previo_arr[i]
        if np.isnan(objetivo):
            continue
        limite = min(n, i + 1 + hold_max)
        salida_idx = None
        for j in range(i + 1, limite):
            if close_arr[j] > objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite - 1
            if salida_idx <= i:
                salida_idx = min(i + 1, n - 1)
        exits.iloc[salida_idx] = True

    return entries, exits
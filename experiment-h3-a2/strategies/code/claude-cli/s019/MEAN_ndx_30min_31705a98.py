import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (100, 300, "int"),
    "n_corta": (10, 40, "int"),
    "n_atr": (7, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_larga, n_corta, n_atr, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    sma_corta = close.rolling(n_corta, min_periods=n_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    umbral_dist = sma_corta - k_atr * atr
    dist_atr = (close - sma_corta) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["umbral_entrada"] = umbral_dist
    out["dist_atr"] = dist_atr
    out["tendencia_alcista"] = close > sma_larga
    return out


def generate_signals(df, n_larga, n_corta, n_atr, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_larga, n_corta, n_atr, k_atr, hold_max)

    tendencia_alcista = close > ind["sma_larga"]
    retroceso_profundo = close < (ind["sma_corta"] - k_atr * ind["atr"])

    valid = ind["sma_larga"].notna() & ind["sma_corta"].notna() & ind["atr"].notna()

    entries_raw = tendencia_alcista & retroceso_profundo & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            recuperada = close.iloc[i] >= ind["sma_corta"].iloc[i] if not math.isnan(ind["sma_corta"].iloc[i]) else False
            tiempo_agotado = (i - entry_idx) >= hold_max
            if recuperada or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits
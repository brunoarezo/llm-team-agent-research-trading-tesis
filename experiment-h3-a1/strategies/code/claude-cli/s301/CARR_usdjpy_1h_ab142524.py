import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 300, "int"),
    "n_corta": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_retroceso": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_tendencia, n_corta, atr_n, k_retroceso, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_corta = close.rolling(n_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    umbral_retroceso = sma_corta - k_retroceso * atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["umbral_retroceso"] = umbral_retroceso
    out["close"] = close
    return out


def generate_signals(df, n_tendencia, n_corta, atr_n, k_retroceso, hold_max):
    ind = indicators(df, n_tendencia, n_corta, atr_n, k_retroceso, hold_max)
    close = df["close"]

    tendencia_activa = close > ind["sma_tendencia"]
    retroceso_superficial = (close < ind["sma_corta"]) & (close >= ind["umbral_retroceso"])

    entry_signal = tendencia_activa & retroceso_superficial
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    valid = ind["sma_tendencia"].notna() & ind["sma_corta"].notna() & ind["atr"].notna()

    for i in range(n):
        if in_position:
            bars_in_position += 1
            resuelto = close.iloc[i] > ind["sma_corta"].iloc[i] if not pd.isna(ind["sma_corta"].iloc[i]) else False
            rota = close.iloc[i] < ind["sma_tendencia"].iloc[i] if not pd.isna(ind["sma_tendencia"].iloc[i]) else False
            if resuelto or rota or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if i > 0 and valid.iloc[i - 1] and entry_signal.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits
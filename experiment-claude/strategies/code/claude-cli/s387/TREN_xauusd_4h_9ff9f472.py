import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (15, 50, "int"),
    "n_salida": (5, 25, "int"),
    "n_tendencia": (30, 150, "int"),
    "atr_periodo": (7, 25, "int"),
    "pct_umbral": (0.20, 0.50, "float"),
}


def indicators(df, n_canal, n_salida, n_tendencia, atr_periodo, pct_umbral):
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
    atr = tr.rolling(atr_periodo).mean()
    atr_norm = atr / close

    rank_pct = atr_norm.rolling(250).apply(
        lambda x: (x < x[-1]).sum() / len(x) if len(x) > 0 else np.nan,
        raw=True,
    )

    canal_entrada = high.shift(1).rolling(n_canal).max()
    canal_salida = low.shift(1).rolling(n_salida).min()
    media_tendencia = close.rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["atr_norm_rank"] = rank_pct
    out["canal_entrada"] = canal_entrada
    out["canal_salida"] = canal_salida
    out["media_tendencia"] = media_tendencia
    return out


def generate_signals(df, n_canal, n_salida, n_tendencia, atr_periodo, pct_umbral):
    ind = indicators(df, n_canal, n_salida, n_tendencia, atr_periodo, pct_umbral)
    close = df["close"]

    entries = (
        (close > ind["canal_entrada"])
        & (ind["atr_norm_rank"] <= pct_umbral)
        & (close > ind["media_tendencia"])
    ).fillna(False)

    exits = (
        (close < ind["canal_salida"]) | (close < ind["media_tendencia"])
    ).fillna(False)

    return entries, exits
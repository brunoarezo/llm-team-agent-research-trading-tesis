import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_sma": (30, 70, "int"),
    "periodo_atr": (12, 40, "int"),
    "z_entrada": (1.2, 2.6, "float"),
    "filtro_tendencia": (0.3, 1.0, "float"),
    "barras_max": (10, 40, "int"),
}


def indicators(df, periodo_sma, periodo_atr, z_entrada, filtro_tendencia, barras_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(periodo_sma).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(periodo_atr).mean()

    z_score = (close - sma) / atr

    sma_ref = sma.shift(periodo_sma)
    sma_drift = (sma - sma_ref).abs() / atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["z_score"] = z_score
    out["sma_drift"] = sma_drift
    out["sin_tendencia"] = sma_drift < filtro_tendencia
    return out


def generate_signals(df, periodo_sma, periodo_atr, z_entrada, filtro_tendencia, barras_max):
    ind = indicators(df, periodo_sma, periodo_atr, z_entrada, filtro_tendencia, barras_max)
    close = df["close"]

    cond_desviacion = ind["z_score"] < -z_entrada
    cond_sin_tendencia = ind["sin_tendencia"]

    entries = (cond_desviacion & cond_sin_tendencia).fillna(False)

    valid = ind["sma"].notna() & ind["atr"].notna() & ind["sma_drift"].notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            vuelta_media = close.iloc[i] > ind["sma"].iloc[i]
            tiempo_agotado = (i - entry_idx) >= barras_max
            if vuelta_media or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
            entries.iloc[i] = entries.iloc[i] and (not exits.iloc[i])

    return entries, exits
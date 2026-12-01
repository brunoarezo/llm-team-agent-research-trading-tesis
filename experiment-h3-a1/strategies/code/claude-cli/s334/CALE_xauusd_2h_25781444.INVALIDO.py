import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_tendencia": (20, 200, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_entrada, n_tendencia, hold_bars):
    close = df["close"]
    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    hora_barra = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["hora_barra"] = hora_barra
    out["tendencia_alcista"] = close > sma_tendencia
    return out


def generate_signals(df, hora_entrada, n_tendencia, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_entrada, n_tendencia, hold_bars)

    hora_barra = ind["hora_barra"]
    tendencia_alcista = ind["tendencia_alcista"].fillna(False)
    es_habil = pd.Series(df.index.dayofweek, index=df.index) < 5

    entries = (hora_barra == hora_entrada) & es_habil & tendencia_alcista
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits[j] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits
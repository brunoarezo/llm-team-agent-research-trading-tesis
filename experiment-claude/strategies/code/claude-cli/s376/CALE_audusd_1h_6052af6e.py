import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_largo": (20, 200, "int"),
    "hold_bars": (12, 96, "int"),
}


def indicators(df, hora_entrada, ma_largo, hold_bars):
    close = df["close"]
    sma_largo = close.rolling(window=ma_largo).mean()
    close_prev = close.shift(1)
    sma_prev = sma_largo.shift(1)
    tendencia_alcista = (close_prev > sma_prev).astype(float)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    es_miercoles_hora = ((dow == 2) & (hour == hora_entrada)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["tendencia_alcista"] = tendencia_alcista
    out["es_miercoles_hora"] = es_miercoles_hora
    return out


def generate_signals(df, hora_entrada, ma_largo, hold_bars):
    ind = indicators(df, hora_entrada, ma_largo, hold_bars)

    entries = (ind["es_miercoles_hora"] == 1.0) & (ind["tendencia_alcista"] == 1.0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits
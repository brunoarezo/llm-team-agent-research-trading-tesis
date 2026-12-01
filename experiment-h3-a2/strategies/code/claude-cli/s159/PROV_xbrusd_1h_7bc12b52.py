import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "n_tramo": (2, 8, "int"),
    "hold_bars": (8, 30, "int"),
}


def indicators(df, hora_entrada, n_tramo, hold_bars):
    close = df["close"]
    ret_tramo = close - close.shift(n_tramo)

    out = pd.DataFrame(index=df.index)
    out["ret_tramo"] = ret_tramo
    out["hora"] = df.index.hour
    out["es_hora_entrada"] = (out["hora"] == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, n_tramo, hold_bars):
    ind = indicators(df, hora_entrada, n_tramo, hold_bars)

    es_hora = ind["es_hora_entrada"] == 1
    tramo_negativo = ind["ret_tramo"] < 0

    entries = (es_hora & tramo_negativo).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits
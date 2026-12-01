import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "ancla_n": (100, 400, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, hora_entrada, ancla_n, hold_bars):
    sma_ancla = df["close"].rolling(window=ancla_n, min_periods=ancla_n).mean()
    por_encima_ancla = (df["close"] > sma_ancla).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_ancla"] = sma_ancla
    out["por_encima_ancla"] = por_encima_ancla
    out["hora"] = df.index.hour.astype(float)
    return out


def generate_signals(df, hora_entrada, ancla_n, hold_bars):
    close = df["close"]

    sma_ancla = close.rolling(window=ancla_n, min_periods=ancla_n).mean()
    filtro_tendencia = close > sma_ancla

    hora = df.index.hour
    es_hora_entrada = hora == hora_entrada

    entries = es_hora_entrada & filtro_tendencia
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars

    exits = np.zeros(n, dtype=bool)
    valid = exit_positions < n
    exits[exit_positions[valid]] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits
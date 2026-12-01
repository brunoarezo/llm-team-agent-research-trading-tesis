import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 18, "int"),
    "ma_n": (10, 60, "int"),
    "atr_mult": (1.0, 3.5, "float"),
    "hold_bars": (2, 10, "int"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_mult, hold_bars, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = hora == hora_entrada

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr"] = atr
    out["es_hora_entrada"] = es_hora_entrada
    out["tendencia_alcista"] = close > sma
    out["rango_normal"] = tr <= (atr_mult * atr)
    return out


def generate_signals(df, hora_entrada, ma_n, atr_mult, hold_bars, atr_n):
    ind = indicators(df, hora_entrada, ma_n, atr_mult, hold_bars, atr_n)

    entries = (
        ind["es_hora_entrada"]
        & ind["tendencia_alcista"]
        & ind["rango_normal"]
        & ind["sma"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits_arr[exit_positions[valid]] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
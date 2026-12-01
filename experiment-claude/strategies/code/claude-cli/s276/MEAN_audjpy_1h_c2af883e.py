import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 120, "int"),
    "k": (1.0, 4.0, "float"),
    "anchor_n": (10, 80, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k, anchor_n, hold_max):
    close = df["close"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    banda_inf = sma - k * std

    sma_ref = sma.shift(anchor_n)
    carry_alcista = sma - sma_ref

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["banda_inf"] = banda_inf
    out["sma_ref"] = sma_ref
    out["carry_alcista"] = carry_alcista
    return out


def generate_signals(df, ma_n, k, anchor_n, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, k, anchor_n, hold_max)
    banda_inf = ind["banda_inf"]
    sma = ind["sma"]
    carry_alcista = ind["carry_alcista"]

    perforo = low < banda_inf
    recupero = close > banda_inf
    estabilizado = close > close.shift(1)
    ancla_alcista = carry_alcista > 0

    entries = (perforo & recupero & estabilizado & ancla_alcista).fillna(False)

    salida_ancla = (close > sma).fillna(False)

    entries_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = np.zeros(n, dtype=bool)
    salida_ancla_arr = salida_ancla.to_numpy()

    last_exit_covered = -1
    for start in entries_idx:
        if start <= last_exit_covered:
            continue
        limite = min(start + hold_max, n - 1)
        exit_pos = None
        for j in range(start + 1, limite + 1):
            if salida_ancla_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limite
        exits[exit_pos] = True
        last_exit_covered = exit_pos

    exits = pd.Series(exits, index=df.index)

    return entries, exits
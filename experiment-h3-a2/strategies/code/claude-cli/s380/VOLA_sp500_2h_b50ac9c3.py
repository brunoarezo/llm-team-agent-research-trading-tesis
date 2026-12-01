import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_lookback": (5, 40, "int"),
    "exp_mult": (1.1, 3.0, "float"),
    "min_lookback": (3, 30, "int"),
    "recup_pct": (0.4, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_lookback, exp_mult, min_lookback, recup_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = rango.rolling(atr_lookback).mean().shift(1)

    low_min = low.rolling(min_lookback).min()
    es_minimo = (low <= low_min)

    rango_seguro = rango.replace(0, np.nan)
    recup_ratio = (close - low) / rango_seguro

    expansion = rango > (exp_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["low_min"] = low_min
    out["recup_ratio"] = recup_ratio
    out["expansion"] = expansion.astype(float)
    out["es_minimo"] = es_minimo.astype(float)

    return out


def generate_signals(df, atr_lookback, exp_mult, min_lookback, recup_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = rango.rolling(atr_lookback).mean().shift(1)

    low_min = low.rolling(min_lookback).min()
    es_minimo = low <= low_min

    rango_seguro = rango.replace(0, np.nan)
    recup_ratio = (close - low) / rango_seguro

    expansion = rango > (exp_mult * atr)
    recuperacion = recup_ratio > recup_pct

    entries = (expansion & es_minimo & recuperacion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if close_vals[j] > entry_high:
                salida_idx = j
                break
        if salida_idx < n:
            exits.iloc[salida_idx] = True

    return entries, exits
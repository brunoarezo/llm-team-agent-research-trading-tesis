import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (3, 15, "int"),
    "pct": (5.0, 40.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "trail_n": (2, 8, "int"),
}


def indicators(df, comp_n, pct, vol_mult, hold_bars, trail_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    # Rango medio de las últimas comp_n barras (excluye la barra actual)
    comp_range = rng.rolling(comp_n).mean().shift(1)

    # Percentil bajo del rango de compresión sobre las últimas 100 barras
    # (calculado en cada punto solo con datos pasados, sin mirar al futuro)
    pct_threshold = comp_range.rolling(100, min_periods=20).quantile(pct / 100.0)

    # Máximo de las comp_n barras previas (excluye la actual)
    prior_high = high.rolling(comp_n).max().shift(1)

    # Volumen medio de 20 barras (excluye la actual)
    vol_avg20 = volume.rolling(20).mean().shift(1)

    # Mínimo de las últimas trail_n barras previas (para el trailing de salida)
    trail_low = low.rolling(trail_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["comp_range"] = comp_range
    out["pct_threshold"] = pct_threshold
    out["prior_high"] = prior_high
    out["vol_avg20"] = vol_avg20
    out["trail_low"] = trail_low
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, comp_n, pct, vol_mult, hold_bars, trail_n):
    ind = indicators(df, comp_n, pct, vol_mult, hold_bars, trail_n)

    is_compressed = ind["comp_range"] < ind["pct_threshold"]
    breaks_high = df["close"] > ind["prior_high"]
    vol_confirm = ind["volume"] > (vol_mult * ind["vol_avg20"])

    entries = (is_compressed & breaks_high & vol_confirm).fillna(False)

    trail_exit = (df["close"] < ind["trail_low"]).fillna(False)

    # Salida temporal: hold_bars barras después de cada entrada
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    time_exit = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            time_exit[j] = True

    time_exit = pd.Series(time_exit, index=df.index)

    exits = (trail_exit | time_exit).fillna(False)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "n_lookback": (5, 40, "int"),
    "rango_mult": (1.0, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, n_lookback, rango_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low
    rng_avg20 = rng.rolling(20, min_periods=20).mean()

    close_prev = close.shift(1)
    close_lookback = close.shift(1 + n_lookback)
    rng_prev = rng.shift(1)
    rng_avg20_prev = rng_avg20.shift(1)

    retroceso = close_prev - close_lookback
    no_expansion_ratio = rng_prev / rng_avg20_prev

    high_lookback_max = high.shift(1).rolling(n_lookback, min_periods=n_lookback).max()

    hora = df.index.hour
    en_ventana = (hora == (hora_entrada % 24))

    out = pd.DataFrame(index=df.index)
    out["retroceso"] = retroceso
    out["rng_prev"] = rng_prev
    out["rng_avg20_prev"] = rng_avg20_prev
    out["no_expansion_ratio"] = no_expansion_ratio
    out["high_lookback_max"] = high_lookback_max
    out["en_ventana"] = en_ventana.astype(float)

    return out


def generate_signals(df, hora_entrada, n_lookback, rango_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_entrada, n_lookback, rango_mult, hold_bars)

    cond_retroceso = ind["retroceso"] < 0
    cond_no_expansion = ind["no_expansion_ratio"] <= rango_mult
    cond_ventana = ind["en_ventana"] > 0.5

    valid = ind["retroceso"].notna() & ind["no_expansion_ratio"].notna()

    entries = (cond_ventana & cond_retroceso & cond_no_expansion & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    high_lookback_max = ind["high_lookback_max"]
    close_vals = close.to_numpy()
    hlm_vals = high_lookback_max.to_numpy()

    for pos in entry_positions:
        target_pos = pos
        exit_pos = None
        threshold = hlm_vals[pos]
        limit = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, limit + 1):
            if not np.isnan(threshold) and close_vals[j] > threshold:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits
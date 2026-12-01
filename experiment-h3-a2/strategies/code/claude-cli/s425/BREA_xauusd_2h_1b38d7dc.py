import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (15, 50, "int"),
    "compress_lookback": (8, 35, "int"),
    "compress_pct": (0.2, 0.6, "float"),
    "trail_n": (5, 18, "int"),
    "hold_bars": (8, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, breakout_n, compress_lookback, compress_pct, trail_n, hold_bars):
    tr = _true_range(df)

    # Mediana del rango verdadero en las compress_lookback barras previas a t
    # (excluye la barra actual: shift(1) antes del rolling).
    median_tr_prev = tr.shift(1).rolling(window=compress_lookback, min_periods=compress_lookback).median()

    # Percentil compress_pct de esa mediana sobre las últimas 250 barras,
    # calculado solo con información hasta t-1 (ya viene desplazado por el shift anterior).
    pct_threshold = median_tr_prev.rolling(window=250, min_periods=50).quantile(compress_pct)

    is_compressed = median_tr_prev < pct_threshold

    # Nivel de ruptura: máximo de las breakout_n barras previas a t (no incluye t).
    prior_high = df["high"].shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()
    breakout_level = prior_high

    # Nivel de salida por canal corto: mínimo de las trail_n barras previas a t.
    prior_low = df["low"].shift(1).rolling(window=trail_n, min_periods=trail_n).min()
    trail_level = prior_low

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["median_tr_prev"] = median_tr_prev
    out["pct_threshold"] = pct_threshold
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout_level"] = breakout_level
    out["trail_level"] = trail_level
    out["close"] = df["close"]
    return out


def generate_signals(df, breakout_n, compress_lookback, compress_pct, trail_n, hold_bars):
    ind = indicators(df, breakout_n, compress_lookback, compress_pct, trail_n, hold_bars)

    is_compressed = ind["is_compressed"] == 1.0
    breakout = df["close"] > ind["breakout_level"]

    raw_entry = (is_compressed & breakout).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    trail_level = ind["trail_level"]
    close = df["close"]

    raw_entry_vals = raw_entry.values
    trail_vals = trail_level.values
    close_vals = close.values

    for i in range(n):
        if in_position:
            bars_held += 1
            trail_val = trail_vals[i]
            exit_trail = (not np.isnan(trail_val)) and (close_vals[i] < trail_val)
            exit_time = bars_held >= hold_bars
            if exit_trail or exit_time:
                exits.iat[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0

    return entries, exits
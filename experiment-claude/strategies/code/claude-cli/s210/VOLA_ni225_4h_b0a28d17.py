import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "comp_pct": (10.0, 50.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}

_WIDTH_LOOKBACK = 100
_MIN_LOOKBACK = 20


def indicators(df, don_n, comp_pct, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo/mínimo de las don_n barras previas,
    # excluyendo siempre la barra actual (shift(1) antes del rolling).
    don_high = high.shift(1).rolling(don_n, min_periods=don_n).max()
    don_low = low.shift(1).rolling(don_n, min_periods=don_n).min()

    # Anchura relativa del canal, referida al cierre previo (causal).
    width = (don_high - don_low) / close.shift(1)

    # Percentil móvil de la anchura sobre las últimas _WIDTH_LOOKBACK barras
    # (ventana que termina en la barra actual; width en cada instante ya solo
    # depende de datos hasta la barra anterior, así que no hay fuga de futuro).
    q = min(max(comp_pct / 100.0, 0.0), 1.0)
    width_threshold = width.rolling(_WIDTH_LOOKBACK, min_periods=_MIN_LOOKBACK).quantile(q)

    # Canal de salida (trailing Donchian), también excluyendo la barra actual.
    exit_low = low.shift(1).rolling(salida_n, min_periods=salida_n).min()

    out = pd.DataFrame(index=df.index)
    out["don_high"] = don_high
    out["don_low"] = don_low
    out["width"] = width
    out["width_threshold"] = width_threshold
    out["exit_low"] = exit_low
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, don_n, comp_pct, salida_n, hold_max):
    ind = indicators(df, don_n, comp_pct, salida_n, hold_max)
    close = df["close"]

    compression = ind["width"] <= ind["width_threshold"]
    breakout = close > ind["don_high"]

    entries_raw = (compression & breakout).fillna(False)
    exit_trailing = (close < ind["exit_low"]).fillna(False)

    n = len(df)
    entries_vals = entries_raw.values
    exit_vals = exit_trailing.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0
                entries_out[i] = True
        else:
            bars_in_pos += 1
            force_exit = bars_in_pos >= hold_max
            if exit_vals[i] or force_exit:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits
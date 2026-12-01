import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "atr_n": (5, 30, "int"),
    "d_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df_a, df_b, lookback, atr_n, d_entry, hold_max):
    # Alinear por timestamp común (solo barras presentes en ambas patas).
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    # Diferencial en dólares por barril: la magnitud ancladda físicamente.
    s = a["close"] - b["close"]

    # Media móvil del spread (usa solo pasado y la barra actual cerrada).
    mean_s = s.rolling(lookback, min_periods=lookback).mean()

    # Volatilidad de cada pata vía ATR, promediada entre ambas.
    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a = tr_a.rolling(atr_n, min_periods=atr_n).mean()
    atr_b = tr_b.rolling(atr_n, min_periods=atr_n).mean()
    atr_avg = (atr_a + atr_b) / 2.0
    atr_avg_safe = atr_avg.mask(atr_avg <= 0, np.nan)

    # Desviación normalizada del spread.
    d = (s - mean_s) / atr_avg_safe

    out = pd.DataFrame(
        {
            "s": s,
            "mean_s": mean_s,
            "atr_avg": atr_avg,
            "d": d,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, atr_n, d_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, atr_n, d_entry, hold_max)
    d = ind["d"]
    idx = d.index
    n = len(d)

    entry_long = pd.Series(False, index=idx)
    exit_long = pd.Series(False, index=idx)
    entry_short = pd.Series(False, index=idx)
    exit_short = pd.Series(False, index=idx)

    d_vals = d.values
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        val = d_vals[i]
        if np.isnan(val):
            continue

        if position == 0:
            if val < -d_entry:
                position = 1
                bars_held = 0
                entry_long.iat[i] = True
            elif val > d_entry:
                position = -1
                bars_held = 0
                entry_short.iat[i] = True

        elif position == 1:
            bars_held += 1
            if val >= 0.0 or bars_held >= hold_max:
                exit_long.iat[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if val <= 0.0 or bars_held >= hold_max:
                exit_short.iat[i] = True
                position = 0
                bars_held = 0

    return entry_long, exit_long, entry_short, exit_short
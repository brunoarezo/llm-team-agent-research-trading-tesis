import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (10, 60, "int"),          # barras para el máximo de ruptura (y su mitad para el mínimo de salida)
    "M": (5, 30, "int"),           # barras para el ATR (rango medio) previo a la ruptura
    "pct_comp": (0.05, 0.5, "float"),  # percentil máximo de ATR para considerar "rango comprimido"
    "hold_max": (5, 40, "int"),    # barras máximas en posición antes de forzar salida por tiempo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _causal_percentile(series, window):
    # Percentil (0-1) del último valor de cada ventana respecto a los `window`
    # valores previos (incluido él mismo). Solo usa datos ya conocidos en t.
    def _rank_last(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    return series.rolling(window=window, min_periods=window).apply(_rank_last, raw=True)


def indicators(df, N, M, pct_comp, hold_max):
    N = int(N)
    M = int(M)
    hold_max = int(hold_max)
    N_half = max(2, N // 2)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo/mínimo previos, calculados EXCLUYENDO la barra actual (shift(1)).
    prev_high_N = high.rolling(window=N, min_periods=N).max().shift(1)
    prev_low_half = low.rolling(window=N_half, min_periods=N_half).min().shift(1)

    # ATR (rango medio) de las M barras terminadas ANTES de la barra actual.
    tr = _true_range(df)
    atr_M = tr.rolling(window=M, min_periods=M).mean()
    atr_prior = atr_M.shift(1)

    # Percentil causal del ATR previo sobre las últimas 250 barras.
    atr_percentile = _causal_percentile(atr_prior, window=250)

    breakout = close > prev_high_N
    compressed = atr_percentile < pct_comp
    entry_raw = (breakout & compressed).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["prev_high_N"] = prev_high_N
    out["prev_low_half"] = prev_low_half
    out["atr_prior"] = atr_prior
    out["atr_percentile"] = atr_percentile
    out["breakout"] = breakout.astype(float)
    out["compressed"] = compressed.astype(float)
    out["entry_raw"] = entry_raw.astype(float)
    out["hold_max"] = float(hold_max)

    return out


def generate_signals(df, N, M, pct_comp, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df, N, M, pct_comp, hold_max)
    close = df["close"]
    entry_raw = ind["entry_raw"].fillna(0).astype(bool)
    exit_low = ind["prev_low_half"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.to_numpy()
    exit_low_vals = exit_low.to_numpy()
    entry_raw_vals = entry_raw.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            low_level = exit_low_vals[i]
            cond_break_low = (not math.isnan(low_level)) and (close_vals[i] < low_level)
            cond_time = bars_held >= hold_max
            if cond_break_low or cond_time:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits
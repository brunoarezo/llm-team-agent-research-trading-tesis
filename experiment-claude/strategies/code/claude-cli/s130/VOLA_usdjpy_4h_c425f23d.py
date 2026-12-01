import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "pctl_comp": (5.0, 40.0, "float"),
    "lookback_pctl": (40, 200, "int"),
    "n_canal": (10, 60, "int"),
    "k_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _rolling_percentile_rank(series, window):
    # Percentil (0-100) del valor actual dentro de su propia ventana causal
    # [t-window+1, t]. No usa datos futuros: solo el valor presente y pasados.
    def _pct(x):
        last = x[-1]
        return (x <= last).mean() * 100.0

    return series.rolling(window=window, min_periods=window).apply(_pct, raw=True)


def indicators(df, atr_period, pctl_comp, lookback_pctl, n_canal, k_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_percentile = _rolling_percentile_rank(atr, lookback_pctl)

    # Canal de ruptura: máximo de las n_canal barras PREVIAS, excluyendo la actual.
    channel_high = df["high"].rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["channel_high"] = channel_high
    return out


def generate_signals(df, atr_period, pctl_comp, lookback_pctl, n_canal, k_atr):
    ind = indicators(df, atr_period, pctl_comp, lookback_pctl, n_canal, k_atr)
    atr = ind["atr"]
    atr_percentile = ind["atr_percentile"]
    channel_high = ind["channel_high"]
    close = df["close"]

    # Compresión "materializada con datos cerrados": se exige que el percentil
    # de ATR ya estuviera por debajo del umbral en la barra PREVIA (cerrada),
    # antes de evaluar la ruptura de la barra actual.
    compression = atr_percentile.shift(1) < pctl_comp
    breakout = close > channel_high
    raw_entry = (compression & breakout).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    max_hold_bars = 30
    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            atr_now = atr_vals[i]
            stop_ok = not np.isnan(atr_now)
            trailing_stop = highest_since_entry - k_atr * atr_now if stop_ok else -np.inf
            bars_held = i - entry_idx

            if (stop_ok and close_vals[i] < trailing_stop) or (bars_held >= max_hold_bars):
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
                continue

        if (not in_position) and raw_entry_vals[i] and not np.isnan(atr_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            highest_since_entry = close_vals[i]

    return entries, exits
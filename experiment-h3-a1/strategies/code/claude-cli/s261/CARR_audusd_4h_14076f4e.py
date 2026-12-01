import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),      # ventana de la media de tendencia y del máximo previo
    "atr_n": (5, 30, "int"),         # ventana del ATR usado para medir la profundidad del retroceso
    "pull_min": (0.0, 1.5, "float"), # retroceso mínimo (en ATR) por debajo del máximo previo
    "pull_max": (0.5, 3.5, "float"), # retroceso máximo (en ATR) por debajo del máximo previo
    "hold_bars": (3, 40, "int"),     # barras máximas en posición antes de salir por tiempo
}


def indicators(df, trend_n, atr_n, pull_min, pull_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia y su pendiente sobre trend_n barras
    sma_trend = close.rolling(trend_n).mean()
    sma_slope = sma_trend - sma_trend.shift(trend_n)

    # Máximo de las trend_n barras cerradas previas (excluye la barra actual)
    prev_high_max = high.shift(1).rolling(trend_n).max()

    # ATR(atr_n) clásico, usando solo información hasta la barra actual
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n).mean()

    # Profundidad del retroceso actual, en múltiplos de ATR, respecto al máximo previo
    pullback_atr = (prev_high_max - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_slope"] = sma_slope
    out["prev_high_max"] = prev_high_max
    out["atr"] = atr
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, trend_n, atr_n, pull_min, pull_max, hold_bars):
    ind = indicators(df, trend_n, atr_n, pull_min, pull_max, hold_bars)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    sma_slope = ind["sma_slope"]
    pullback_atr = ind["pullback_atr"]

    raw_entry = (
        (close > sma_trend)
        & (sma_slope > 0)
        & (pullback_atr >= pull_min)
        & (pullback_atr <= pull_max)
    ).fillna(False)

    close_arr = close.values
    sma_arr = sma_trend.values
    raw_entry_arr = raw_entry.values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            sma_i = sma_arr[i]
            sma_break = (not np.isnan(sma_i)) and (close_arr[i] < sma_i)
            time_exit = bars_held >= hold_bars
            if sma_break or time_exit:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
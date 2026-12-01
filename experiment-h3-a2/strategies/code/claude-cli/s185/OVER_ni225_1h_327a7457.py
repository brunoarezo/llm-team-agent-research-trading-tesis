import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (13, 16, "int"),
    "trend_n": (30, 150, "int"),
    "hold_bars": (10, 22, "int"),
}


def indicators(df, close_hour, trend_n, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    hour = df.index.hour
    is_close_bar = pd.Series(hour == close_hour, index=df.index)

    bullish_regime = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["is_close_bar"] = is_close_bar.astype(float)
    out["bullish_regime"] = bullish_regime.astype(float)
    return out


def generate_signals(df, close_hour, trend_n, hold_bars):
    close = df["close"]
    n = len(df)

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    bullish_regime = close > sma_trend

    hour = df.index.hour
    is_close_bar = (hour == close_hour)

    entries = is_close_bar & bullish_regime
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)
    target_idx = entry_idx + hold_bars
    valid = target_idx < n
    exit_mask[target_idx[valid]] = True

    # Si una entrada cae fuera de rango (no hay barra de salida disponible),
    # anulamos esa entrada para no dejar la posición abierta sin cierre.
    if (~valid).any():
        entries_arr = entries.to_numpy().copy()
        entries_arr[entry_idx[~valid]] = False
        entries = pd.Series(entries_arr, index=df.index)

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits
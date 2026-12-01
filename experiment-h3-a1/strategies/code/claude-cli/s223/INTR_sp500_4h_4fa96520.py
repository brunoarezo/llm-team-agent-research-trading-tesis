import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_pos": (0.15, 0.50, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "atr_n": (7, 30, "int"),
    "trend_n": (30, 120, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, close_pos, range_mult, atr_n, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    range_ratio = (high - low) / atr.replace(0, np.nan)

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["close_position"] = close_position
    out["range_ratio"] = range_ratio
    out["atr"] = atr
    out["trend_sma"] = trend_sma
    out["above_trend"] = close > trend_sma
    return out


def generate_signals(df, close_pos, range_mult, atr_n, trend_n, hold_bars):
    ind = indicators(df, close_pos, range_mult, atr_n, trend_n, hold_bars)

    weak_close = ind["close_position"] < close_pos
    strong_range = ind["range_ratio"] > range_mult
    uptrend = ind["above_trend"]

    signal_bar = weak_close & strong_range & uptrend
    signal_bar = signal_bar.fillna(False)

    # Entrada en la apertura de la barra siguiente a la barra de señal.
    entries = signal_bar.shift(1).fillna(False)

    # Salida hold_bars barras después de la entrada (por defecto, cierre de
    # la primera barra de 4h siguiente a la entrada, que cubre la reapertura).
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
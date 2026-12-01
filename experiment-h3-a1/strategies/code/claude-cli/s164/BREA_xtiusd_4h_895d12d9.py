import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (10, 60, "int"),
    "close_pos": (0.4, 0.9, "float"),
    "max_range_atr": (1.0, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, don_n, exit_n, close_pos, max_range_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian sobre CIERRES previos (excluye la barra actual)
    entry_channel_high = close.shift(1).rolling(don_n).max()
    exit_channel_low = close.shift(1).rolling(exit_n).min()

    # Posición del cierre dentro de su propio rango
    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0, np.nan)

    # ATR(14) clásico, usando solo información hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["bar_range"] = bar_range
    out["close_position"] = close_position
    out["atr"] = atr
    out["range_atr_ratio"] = bar_range / atr.replace(0, np.nan)
    return out


def generate_signals(df, don_n, exit_n, close_pos, max_range_atr, atr_n):
    ind = indicators(df, don_n, exit_n, close_pos, max_range_atr, atr_n)
    close = df["close"]

    breakout = close > ind["entry_channel_high"]
    quality_close = ind["close_position"] > close_pos
    no_climax = ind["bar_range"] <= (max_range_atr * ind["atr"])

    entries = breakout & quality_close & no_climax
    entries = entries.fillna(False)

    exits = close < ind["exit_channel_low"]
    exits = exits.fillna(False)

    return entries, exits
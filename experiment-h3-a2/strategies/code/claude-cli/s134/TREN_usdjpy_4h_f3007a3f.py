import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (15, 50, "int"),
    "exit_n": (5, 20, "int"),
    "close_pos": (0.5, 0.9, "float"),
    "fast_ma": (10, 40, "int"),
    "slow_ma": (40, 120, "int"),
}


def indicators(df, don_n, exit_n, close_pos, fast_ma, slow_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las don_n barras PREVIAS (excluye la actual)
    entry_channel_high = high.rolling(don_n).max().shift(1)

    # Canal de salida: mínimo de las exit_n barras PREVIAS (excluye la actual)
    exit_channel_low = low.rolling(exit_n).min().shift(1)

    # Posición del cierre dentro del rango de su propia barra
    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    # Medias de tendencia
    ma_fast = close.rolling(fast_ma).mean()
    ma_slow = close.rolling(slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["close_position"] = close_position
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["trend_ok"] = ma_fast > ma_slow
    return out


def generate_signals(df, don_n, exit_n, close_pos, fast_ma, slow_ma):
    ind = indicators(df, don_n, exit_n, close_pos, fast_ma, slow_ma)

    close = df["close"]

    breakout = close > ind["entry_channel_high"]
    strong_close = ind["close_position"] > close_pos
    trend_filter = ind["trend_ok"]

    entries_raw = breakout & strong_close & trend_filter

    # La confirmación se calcula con datos de la barra cerrada; la entrada
    # real se ejecuta en la apertura de la barra siguiente -> se desplaza
    # la señal un paso hacia adelante en el tiempo (uso de información
    # pasada, no futura).
    entries = entries_raw.shift(1).fillna(False).astype(bool)

    exits_raw = close < ind["exit_channel_low"]
    exits = exits_raw.shift(1).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits
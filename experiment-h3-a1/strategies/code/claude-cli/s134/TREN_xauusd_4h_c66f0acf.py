import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_n": (20, 80, "int"),
    "exit_n": (10, 60, "int"),
    "atr_n": (10, 40, "int"),
    "max_hold": (10, 100, "int"),
}


def indicators(df, channel_n, exit_n, atr_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado sobre las atr_n barras previas, excluyendo la barra actual,
    # para no contaminar el umbral de comparación con el propio TR de ruptura.
    atr = true_range.shift(1).rolling(atr_n).mean()

    # Canal de entrada: máximo de las channel_n barras previas (excluida la actual).
    upper_channel = high.shift(1).rolling(channel_n).max()

    # Canal de salida opuesto: mínimo de las exit_n barras previas (excluida la actual).
    lower_exit_channel = low.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["upper_channel"] = upper_channel
    out["lower_exit_channel"] = lower_exit_channel
    return out


def generate_signals(df, channel_n, exit_n, atr_n, max_hold):
    ind = indicators(df, channel_n, exit_n, atr_n, max_hold)
    close = df["close"]

    breakout = close > ind["upper_channel"]
    expansion = ind["true_range"] > ind["atr"]
    entries = (breakout & expansion).fillna(False)

    exit_channel_break = (close < ind["lower_exit_channel"]).fillna(False)

    # Salida por tiempo: barras transcurridas desde la última señal de entrada,
    # calculado únicamente con información pasada (ffill causal, sin mirar adelante).
    n = len(df)
    bar_idx = pd.Series(np.arange(n), index=df.index)
    last_entry_idx = bar_idx.where(entries).ffill()
    bars_since_entry = bar_idx - last_entry_idx
    exit_by_time = (bars_since_entry >= max_hold) & last_entry_idx.notna()

    exits = (exit_channel_break | exit_by_time).fillna(False)

    return entries.astype(bool), exits.astype(bool)
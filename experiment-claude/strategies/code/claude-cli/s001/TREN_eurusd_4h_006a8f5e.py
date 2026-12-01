import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 60, "int"),
    "n_slow": (60, 200, "int"),
    "n_exit": (10, 40, "int"),
}


def indicators(df, n_fast, n_slow, n_exit):
    close = df["close"]
    low = df["low"]

    ema_fast = close.ewm(span=n_fast, adjust=False, min_periods=n_fast).mean()
    ema_slow = close.ewm(span=n_slow, adjust=False, min_periods=n_slow).mean()

    # Mínimo de las últimas n_exit barras, excluyendo la barra actual
    # (shift(1) garantiza que solo usamos información ya conocida al abrir la barra actual).
    channel_low = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    diff = ema_fast - ema_slow

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "ema_diff": diff,
            "channel_low": channel_low,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_fast, n_slow, n_exit):
    ind = indicators(df, n_fast, n_slow, n_exit)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    channel_low = ind["channel_low"]
    close = df["close"]

    diff = ema_fast - ema_slow
    diff_prev = diff.shift(1)

    cross_up = (diff_prev <= 0) & (diff > 0)
    cross_down = (diff_prev >= 0) & (diff < 0)

    entries = cross_up & (close > ema_slow)
    exits = cross_down | (close < channel_low)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 25, "int"),
    "ma_slow": (30, 100, "int"),
    "pull_n": (10, 40, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, ma_fast, ma_slow, pull_n, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    # Máximo reciente calculado SOLO con barras previas (shift(1) antes del
    # rolling) para que "por debajo del máximo" no sea trivialmente cierto
    # por incluir la propia barra actual.
    recent_high = high.shift(1).rolling(pull_n).max()

    # Mínimo del canal de salida, también excluyendo la barra actual para
    # que la ruptura pueda dispararse realmente.
    channel_low = low.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "recent_high": recent_high,
            "channel_low": channel_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, pull_n, exit_n):
    close = df["close"]

    ind = indicators(df, ma_fast, ma_slow, pull_n, exit_n)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    recent_high = ind["recent_high"]
    channel_low = ind["channel_low"]

    trend_up = sma_fast > sma_slow
    shallow_pullback = (close < recent_high) & (close > sma_fast)
    resumption = close > close.shift(1)

    entries = trend_up & shallow_pullback & resumption
    entries = entries.fillna(False)

    break_channel_low = close < channel_low

    ma_cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    exits = break_channel_low | ma_cross_down
    exits = exits.fillna(False)

    return entries, exits
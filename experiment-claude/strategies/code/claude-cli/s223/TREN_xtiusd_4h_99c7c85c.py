import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, atr_n, vol_mult, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_ma100 = atr.rolling(100).mean()

    # Canal Donchian inferior "trailing": mínimo de las últimas exit_n barras
    # PREVIAS a la actual (shift(1)) para no incluir el propio mínimo del día
    # que se está evaluando.
    donchian_trail = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "atr": atr,
            "atr_ma100": atr_ma100,
            "donchian_trail": donchian_trail,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, atr_n, vol_mult, exit_n):
    ind = indicators(df, fast_n, slow_n, atr_n, vol_mult, exit_n)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    atr = ind["atr"]
    atr_ma100 = ind["atr_ma100"]
    donchian_trail = ind["donchian_trail"]

    fast_ma_prev = fast_ma.shift(1)
    slow_ma_prev = slow_ma.shift(1)

    cross_up = (fast_ma_prev <= slow_ma_prev) & (fast_ma > slow_ma)
    cross_down = (fast_ma_prev >= slow_ma_prev) & (fast_ma < slow_ma)

    vol_ok = atr < (atr_ma100 * vol_mult)

    entries = (cross_up & vol_ok).fillna(False)

    channel_exit = df["close"] < donchian_trail
    exits = (channel_exit | cross_down).fillna(False)

    return entries, exits
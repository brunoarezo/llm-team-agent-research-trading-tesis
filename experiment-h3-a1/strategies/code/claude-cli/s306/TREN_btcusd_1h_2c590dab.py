import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 200, "int"),
    "tendencia_n": (20, 150, "int"),
    "salida_n": (5, 60, "int"),
    "hold_max": (50, 500, "int"),
}


def indicators(df, donchian_n, tendencia_n, salida_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(salida_n).min()
    sma_tendencia = close.rolling(tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_tendencia"] = sma_tendencia
    out["close"] = close
    return out


def generate_signals(df, donchian_n, tendencia_n, salida_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(salida_n).min()
    sma_tendencia = close.rolling(tendencia_n).mean()

    breakout = close > donchian_high
    trend_filter = close > sma_tendencia

    entries = (breakout & trend_filter).fillna(False)

    exit_channel = (close < donchian_low_exit).fillna(False)

    entries_idx = np.where(entries.values)[0]
    exit_flags = exit_channel.values.copy()
    n = len(df)

    bars_since_entry = np.full(n, -1, dtype=np.int64)
    last_entry = -1
    for i in range(n):
        if entries.values[i]:
            last_entry = i
        if last_entry >= 0:
            bars_since_entry[i] = i - last_entry
        else:
            bars_since_entry[i] = -1

    time_stop = (bars_since_entry >= hold_max)

    exits = pd.Series(exit_flags | time_stop, index=df.index)

    entries = entries & ~exits

    return entries, exits
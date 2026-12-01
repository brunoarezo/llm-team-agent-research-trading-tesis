import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_n": (30, 150, "int"),
    "exit_n": (5, 30, "int"),
    "max_hold": (10, 90, "int"),
}


def indicators(df, donchian_n, sma_n, exit_n, max_hold):
    close = df["close"]

    # Máximo de las N barras anteriores, excluyendo la barra actual
    donchian_high = close.shift(1).rolling(donchian_n).max()

    # Mínimo de las exit_n barras anteriores, excluyendo la barra actual
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    # Media móvil simple del cierre (usa hasta la barra actual, ya cerrada)
    sma = close.rolling(sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma"] = sma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, sma_n, exit_n, max_hold):
    ind = indicators(df, donchian_n, sma_n, exit_n, max_hold)
    close = ind["close"]

    breakout = close > ind["donchian_high"]
    trend_filter = close > ind["sma"]
    raw_entries = breakout & trend_filter

    raw_exit_channel = close < ind["donchian_low_exit"]

    valid = ind["donchian_high"].notna() & ind["sma"].notna() & ind["donchian_low_exit"].notna()
    raw_entries = raw_entries & valid
    raw_exit_channel = raw_exit_channel & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    raw_entries_arr = raw_entries.to_numpy()
    raw_exit_arr = raw_exit_channel.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if raw_exit_arr[i] or bars_since_entry >= max_hold:
                exits[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
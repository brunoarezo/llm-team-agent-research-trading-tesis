import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 300, "int"),
    "hold_bars": (4, 16, "int"),
    "hora_cierre": (14, 22, "int"),
}


def indicators(df, sma_n, hold_bars, hora_cierre):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    dist_sma = close - sma

    is_close_bar = (df.index.hour == hora_cierre).astype(int)
    is_close_bar = pd.Series(is_close_bar, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dist_sma"] = dist_sma
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, sma_n, hold_bars, hora_cierre):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    is_close_bar = (df.index.hour == hora_cierre)

    raw_entry = is_close_bar & (close > sma)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    entry_positions = np.flatnonzero(raw_entry.to_numpy())

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            entries.iloc[pos] = True
            exits.iloc[exit_pos] = True

    return entries, exits
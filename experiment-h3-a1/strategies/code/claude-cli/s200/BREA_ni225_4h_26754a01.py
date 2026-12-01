import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (8, 60, "int"),
    "M": (5, 40, "int"),
    "factor_participacion": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, N, M, factor_participacion, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    n_exit = max(N // 2, 1)

    breakout_level = high.rolling(window=N).max().shift(1)
    exit_level = low.rolling(window=n_exit).min().shift(1)
    vol_ma = volume.rolling(window=M).mean().shift(1)
    participation_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    out["vol_ma"] = vol_ma
    out["participation_ratio"] = participation_ratio
    return out


def generate_signals(df, N, M, factor_participacion, hold_max):
    close = df["close"]
    ind = indicators(df, N, M, factor_participacion, hold_max)

    breakout_level = ind["breakout_level"]
    exit_level = ind["exit_level"]
    participation_ratio = ind["participation_ratio"]

    entry_condition = (close > breakout_level) & (participation_ratio > factor_participacion)
    entries = entry_condition.fillna(False).astype(bool)

    stop_exit = (close < exit_level).fillna(False)

    idx_arr = np.arange(len(df))
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx
    hold_exit = (bars_since_entry >= hold_max) & entry_idx.notna()
    hold_exit = hold_exit.fillna(False)

    exits = (stop_exit | hold_exit).fillna(False).astype(bool)

    return entries, exits
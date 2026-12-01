import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "banda_n": (10, 50, "int"),
    "banda_k": (1.0, 3.5, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, trend_n, banda_n, banda_k, hold_max):
    close = df["close"]

    trend_sma = close.rolling(trend_n).mean()
    bb_mid = close.rolling(banda_n).mean()
    bb_std = close.rolling(banda_n).std()
    bb_upper = bb_mid + banda_k * bb_std
    bb_lower = bb_mid - banda_k * bb_std

    return pd.DataFrame(
        {
            "trend_sma": trend_sma,
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
        },
        index=df.index,
    )


def generate_signals(df, trend_n, banda_n, banda_k, hold_max):
    ind = indicators(df, trend_n, banda_n, banda_k, hold_max)
    close = df["close"]
    trend_sma = ind["trend_sma"]
    bb_mid = ind["bb_mid"]
    bb_lower = ind["bb_lower"]

    prev_close = close.shift(1)
    prev_lower = bb_lower.shift(1)

    entries = (close > trend_sma) & (prev_close < prev_lower) & (close > bb_lower)
    entries = entries.fillna(False)

    n = len(df)
    bar_pos = np.arange(n)

    # Indice de la ultima entrada conocida hasta cada barra (solo usa el pasado).
    entry_idx = pd.Series(
        np.where(entries.values, bar_pos, np.nan), index=df.index
    ).ffill()

    has_entry = ~entry_idx.isna()
    bars_since_entry = np.where(has_entry.values, bar_pos - entry_idx.values, np.nan)
    hold_exit = has_entry.values & (bars_since_entry >= hold_max)

    revert_exit = (close >= bb_mid).fillna(False).values

    exits = pd.Series(revert_exit | hold_exit, index=df.index)

    return entries, exits
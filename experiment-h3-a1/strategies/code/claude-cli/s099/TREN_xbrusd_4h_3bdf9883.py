import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entry": (35, 80, "int"),
    "m_exit": (10, 35, "int"),
    "atr_n": (7, 28, "int"),
    "k_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_entry, m_exit, atr_n, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(n_entry).max().shift(1)
    donchian_low_exit = low.rolling(m_exit).min().shift(1)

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

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    return out


def generate_signals(df, n_entry, m_exit, atr_n, k_atr):
    close = df["close"]
    ind = indicators(df, n_entry, m_exit, atr_n, k_atr)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    atr = ind["atr"]

    entries = (close > donchian_high) & donchian_high.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    close_vals = close.values
    entries_vals = entries.values
    donchian_low_vals = donchian_low_exit.values
    atr_vals = atr.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
        else:
            channel_exit = (
                not np.isnan(donchian_low_vals[i])
                and close_vals[i] < donchian_low_vals[i]
            )
            atr_val = atr_vals[i]
            stop_exit = (
                not np.isnan(atr_val)
                and close_vals[i] < entry_price - k_atr * atr_val
            )
            if channel_exit or stop_exit:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits
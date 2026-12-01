import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),
    "m_persist": (5, 40, "int"),
    "p_persist": (0.45, 0.85, "float"),
    "t_trail": (3, 25, "int"),
}


def indicators(df, n_breakout, m_persist, p_persist, t_trail):
    close = df["close"]

    highest_close_n = close.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()

    up_close = (close > close.shift(1)).astype(float)
    persistence_frac = up_close.shift(1).rolling(window=m_persist, min_periods=m_persist).mean()

    lowest_close_t = close.shift(1).rolling(window=t_trail, min_periods=t_trail).min()

    out = pd.DataFrame(index=df.index)
    out["highest_close_n"] = highest_close_n
    out["persistence_frac"] = persistence_frac
    out["lowest_close_t"] = lowest_close_t
    out["p_persist_level"] = p_persist
    return out


def generate_signals(df, n_breakout, m_persist, p_persist, t_trail):
    ind = indicators(df, n_breakout, m_persist, p_persist, t_trail)
    close = df["close"]

    breakout_cond = close > ind["highest_close_n"]
    persistence_cond = ind["persistence_frac"] >= p_persist

    entries = (breakout_cond & persistence_cond).fillna(False)

    exits = (close < ind["lowest_close_t"]).fillna(False)

    return entries, exits
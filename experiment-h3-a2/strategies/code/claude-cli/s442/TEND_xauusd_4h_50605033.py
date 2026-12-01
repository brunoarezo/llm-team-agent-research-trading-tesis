import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_len": (12, 90, "int"),
    "clv_len": (8, 60, "int"),
    "clv_enter": (0.52, 0.72, "float"),
    "clv_exit": (0.32, 0.58, "float"),
}


def indicators(df, break_len, clv_len, clv_enter, clv_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    clv = pd.Series(np.where(rng > 0, (close - low) / rng.replace(0, np.nan), 0.5), index=df.index)
    clv = clv.fillna(0.5)

    a_t = clv.rolling(window=clv_len, min_periods=clv_len).mean()

    prior_close_max = close.shift(1).rolling(window=break_len, min_periods=break_len).max()
    prior_close_mean = close.shift(1).rolling(window=break_len, min_periods=break_len).mean()

    out = pd.DataFrame(index=df.index)
    out["clv"] = clv
    out["absorption"] = a_t
    out["prior_close_max"] = prior_close_max
    out["prior_close_mean"] = prior_close_mean

    return out


def generate_signals(df, break_len, clv_len, clv_enter, clv_exit):
    ind = indicators(df, break_len, clv_len, clv_enter, clv_exit)

    close = df["close"]
    a_t = ind["absorption"]
    prior_close_max = ind["prior_close_max"]
    prior_close_mean = ind["prior_close_mean"]

    valid = prior_close_max.notna() & prior_close_mean.notna() & a_t.notna()

    entries = (close > prior_close_max) & (a_t >= clv_enter) & valid
    exits = ((a_t < clv_exit) | (close < prior_close_mean)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
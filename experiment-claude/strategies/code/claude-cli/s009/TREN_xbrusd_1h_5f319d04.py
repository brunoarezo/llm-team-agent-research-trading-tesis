import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_in": (10, 60, "int"),
    "n_out": (5, 40, "int"),
}


def indicators(df, n_in, n_out):
    prev_close = df["close"].shift(1)
    prev_high_ch = df["high"].shift(1).rolling(window=n_in, min_periods=n_in).max()
    prev_low_ch = df["low"].shift(1).rolling(window=n_out, min_periods=n_out).min()

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close
    out["donchian_upper"] = prev_high_ch
    out["donchian_lower"] = prev_low_ch
    return out


def generate_signals(df, n_in, n_out):
    ind = indicators(df, n_in, n_out)

    entries = df["close"] > ind["donchian_upper"]
    exits = df["close"] < ind["donchian_lower"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
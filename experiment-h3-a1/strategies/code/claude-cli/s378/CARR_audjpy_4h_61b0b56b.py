import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "dd_win": (20, 120, "int"),
    "dd_max": (0.03, 0.20, "float"),
}


def indicators(df, ma_len, dd_win, dd_max):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    roll_max = close.rolling(dd_win, min_periods=dd_win).max()
    drawdown = (roll_max - close) / roll_max

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["roll_max"] = roll_max
    out["drawdown"] = drawdown
    out["dd_max"] = dd_max
    return out


def generate_signals(df, ma_len, dd_win, dd_max):
    ind = indicators(df, ma_len, dd_win, dd_max)

    above_ma = df["close"] > ind["ma"]
    below_ma = df["close"] < ind["ma"]
    dd_ok = ind["drawdown"] < dd_max
    dd_bad = ind["drawdown"] >= dd_max

    valid = ind["ma"].notna() & ind["roll_max"].notna()

    entries = (above_ma & dd_ok & valid).fillna(False)
    exits = (below_ma | dd_bad) & valid
    exits = exits.fillna(False)

    return entries, exits
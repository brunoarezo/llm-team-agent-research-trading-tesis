import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "er_len": (12, 48, "int"),
    "entry_er": (0.25, 0.55, "float"),
    "exit_er": (-0.1, 0.2, "float"),
    "smooth": (1, 3, "int"),
}


def indicators(df, er_len, entry_er, exit_er, smooth):
    close = df["close"]

    net_change = close - close.shift(er_len)
    path_length = close.diff().abs().rolling(window=er_len, min_periods=er_len).sum()

    er = net_change / path_length.replace(0.0, np.nan)
    er = er.clip(-1.0, 1.0)

    smooth = int(smooth)
    if smooth > 1:
        s = er.rolling(window=smooth, min_periods=smooth).mean()
    else:
        s = er

    out = pd.DataFrame(index=df.index)
    out["net_change"] = net_change
    out["path_length"] = path_length
    out["er"] = er
    out["s"] = s

    return out


def generate_signals(df, er_len, entry_er, exit_er, smooth):
    ind = indicators(df, er_len, entry_er, exit_er, smooth)
    s = ind["s"]

    entries = (s > entry_er) & s.notna()
    exits = (s < exit_er) & s.notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
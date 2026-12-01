import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (10, 100, "int"),
    "breadth_len": (8, 40, "int"),
    "entry_breadth": (0.5, 0.75, "float"),
    "exit_breadth": (0.25, 0.5, "float"),
}


def indicators(df, ema_len, breadth_len, entry_breadth, exit_breadth):
    close = df["close"]

    ema = close.ewm(span=ema_len, adjust=False).mean()

    up_close = (close > close.shift(1)).astype(float)
    breadth = up_close.rolling(window=breadth_len, min_periods=breadth_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["breadth"] = breadth
    out["close_above_ema"] = close > ema
    return out


def generate_signals(df, ema_len, breadth_len, entry_breadth, exit_breadth):
    ind = indicators(df, ema_len, breadth_len, entry_breadth, exit_breadth)

    close = df["close"]
    ema = ind["ema"]
    breadth = ind["breadth"]

    above_ema = close > ema
    breadth_high = breadth >= entry_breadth
    breadth_low = breadth <= exit_breadth

    entry_cond = (above_ema & breadth_high).fillna(False)
    exit_cond = (breadth_low | ~above_ema).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_cond.to_numpy()
    entries_vals = entries.to_numpy().copy()
    exits_vals = exits.to_numpy().copy()

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_vals[i] = True
                in_position = True
        else:
            if exit_vals[i]:
                exits_vals[i] = True
                in_position = False

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits
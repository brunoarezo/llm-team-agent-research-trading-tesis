import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_fast": (10, 40, "int"),
    "mom_slow": (40, 120, "int"),
    "exit_n": (10, 50, "int"),
    "hold_max": (30, 150, "int"),
}


def indicators(df, mom_fast, mom_slow, exit_n, hold_max):
    close = df["close"]

    ret_fast = close.pct_change(mom_fast)
    ret_slow = close.pct_change(mom_slow)
    ema_exit = close.ewm(span=exit_n, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_fast"] = ret_fast
    out["ret_slow"] = ret_slow
    out["ema_exit"] = ema_exit
    out["close_above_ema"] = close > ema_exit
    return out


def generate_signals(df, mom_fast, mom_slow, exit_n, hold_max):
    close = df["close"]

    ret_fast = close.pct_change(mom_fast)
    ret_slow = close.pct_change(mom_slow)
    ema_exit = close.ewm(span=exit_n, adjust=False).mean()

    cond = (ret_fast > 0) & (ret_slow > 0) & (close > ema_exit)
    cond = cond.fillna(False)

    entries = cond & (~cond.shift(1, fill_value=False))

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_below_ema = (close < ema_exit).fillna(False)
    slow_turns_neg = (ret_slow < 0).fillna(False)

    in_position = False
    bars_held = 0

    idx = df.index
    for i in range(n):
        if in_position:
            bars_held += 1
            if close_below_ema.iloc[i] or slow_turns_neg.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    return entries, exits
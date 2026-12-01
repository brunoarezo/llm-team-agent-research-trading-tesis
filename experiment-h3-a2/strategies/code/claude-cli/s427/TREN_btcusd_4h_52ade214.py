import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_short": (6, 60, "int"),
    "mom_long": (60, 400, "int"),
    "exit_mom": (3, 30, "int"),
}


def indicators(df, mom_short, mom_long, exit_mom):
    close = df["close"]

    mom_short_ret = close / close.shift(mom_short) - 1.0
    mom_long_ret = close / close.shift(mom_long) - 1.0
    exit_mom_ret = close / close.shift(exit_mom) - 1.0

    ema_short = close.ewm(span=mom_short, adjust=False).mean()

    exit_low = close.shift(1).rolling(exit_mom).min()

    out = pd.DataFrame(index=df.index)
    out["mom_short_ret"] = mom_short_ret
    out["mom_long_ret"] = mom_long_ret
    out["exit_mom_ret"] = exit_mom_ret
    out["ema_short"] = ema_short
    out["exit_low"] = exit_low
    return out


def generate_signals(df, mom_short, mom_long, exit_mom):
    ind = indicators(df, mom_short, mom_long, exit_mom)
    close = df["close"]

    entries = (
        (ind["mom_short_ret"] > 0)
        & (ind["mom_long_ret"] > 0)
        & (close > ind["ema_short"])
    )

    exits = (ind["exit_mom_ret"] <= 0) | (close < ind["exit_low"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
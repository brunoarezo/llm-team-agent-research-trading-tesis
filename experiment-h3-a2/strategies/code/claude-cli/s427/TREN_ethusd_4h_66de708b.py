import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (50, 400, "int"),
    "high_lookback": (30, 250, "int"),
    "dd_entry": (0.01, 0.08, "float"),
    "dd_exit": (0.06, 0.30, "float"),
}


def indicators(df, ema_len, high_lookback, dd_entry, dd_exit):
    close = df["close"]

    ema = close.ewm(span=ema_len, adjust=False).mean()

    rolling_max_close = close.rolling(window=high_lookback, min_periods=high_lookback).max()
    drawdown_from_high = (rolling_max_close - close) / rolling_max_close

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["rolling_max_close"] = rolling_max_close
    out["drawdown_from_high"] = drawdown_from_high
    out["above_ema"] = close > ema
    out["dd_entry_threshold"] = dd_entry
    out["dd_exit_threshold"] = dd_exit

    return out


def generate_signals(df, ema_len, high_lookback, dd_entry, dd_exit):
    ind = indicators(df, ema_len, high_lookback, dd_entry, dd_exit)

    close = df["close"]
    above_ema = close > ind["ema"]
    dd = ind["drawdown_from_high"]

    valid = dd.notna() & ind["ema"].notna()

    entries_raw = valid & above_ema & (dd <= dd_entry)
    exits_raw = valid & ((dd > dd_exit) | (close < ind["ema"]))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(len(df)):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
        else:
            if exits_raw.iloc[i]:
                exits.iloc[i] = True
                in_position = False

    return entries, exits
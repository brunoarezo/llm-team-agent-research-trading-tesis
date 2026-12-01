import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "sma_len": (0, 250, "int"),
}


def indicators(df, entry_hour, exit_hour, sma_len):
    close = df["close"]

    if sma_len and sma_len > 0:
        sma = close.rolling(window=sma_len, min_periods=sma_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # Wednesday == 2

    is_wednesday = (dow == 2)
    is_entry_bar = is_wednesday & (hour == entry_hour)
    is_exit_bar = is_wednesday & (hour == exit_hour)

    out = pd.DataFrame(index=idx)
    out["sma"] = sma
    out["close"] = close
    out["is_wednesday"] = is_wednesday
    out["is_entry_bar"] = is_entry_bar
    out["is_exit_bar"] = is_exit_bar
    out["trend_ok"] = close > sma if sma_len and sma_len > 0 else pd.Series(True, index=idx)

    return out


def generate_signals(df, entry_hour, exit_hour, sma_len):
    ind = indicators(df, entry_hour, exit_hour, sma_len)

    trend_filter = True if (not sma_len or sma_len <= 0) else ind["trend_ok"]

    entries = ind["is_entry_bar"] & trend_filter
    exits = ind["is_exit_bar"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits
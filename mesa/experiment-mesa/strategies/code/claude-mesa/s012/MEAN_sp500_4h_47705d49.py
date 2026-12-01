import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (12, 60, "int"),
    "k_rev": (1.0, 2.6, "float"),
}

_BROKER_HOURS = (4, 8, 12, 16, 20)


def _displacement(df, n):
    close = df["close"]
    ret_n = close / close.shift(n) - 1.0
    sigma_n = ret_n.rolling(window=250, min_periods=250).std()
    return ret_n, sigma_n


def indicators(df, n, k_rev):
    ret_n, sigma_n = _displacement(df, n)
    z = ret_n / sigma_n
    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sigma_n"] = sigma_n
    out["z"] = z
    out["threshold"] = -k_rev * sigma_n
    return out


def generate_signals(df, n, k_rev):
    n = int(n)
    close = df["close"]
    ret_n, sigma_n = _displacement(df, n)

    broker_hour = pd.Series(df.index.hour, index=df.index)
    is_broker_hour = broker_hour.isin(_BROKER_HOURS)

    raw_entry = (ret_n < (-k_rev * sigma_n)) & sigma_n.notna() & is_broker_hour

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n_bars):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            target_idx = entry_idx + n
            if i >= target_idx:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "er_entry": (0.35, 0.75, "float"),
    "er_exit": (0.15, 0.45, "float"),
    "ma_n": (20, 80, "int"),
}


def _efficiency_ratio(close, n):
    net_change = (close - close.shift(n)).abs()
    path_sum = close.diff().abs().rolling(window=n, min_periods=n).sum()
    er = net_change / path_sum.replace(0, np.nan)
    return er


def indicators(df, n, er_entry, er_exit, ma_n):
    close = df["close"]

    er = _efficiency_ratio(close, n)
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    direction_up = close > close.shift(n)

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["ma"] = ma
    out["direction_up"] = direction_up
    out["er_entry_threshold"] = er_entry
    out["er_exit_threshold"] = er_exit
    return out


def generate_signals(df, n, er_entry, er_exit, ma_n):
    close = df["close"]

    er = _efficiency_ratio(close, n)
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    direction_up = close > close.shift(n)

    valid = er.notna() & ma.notna()

    entries = valid & (er > er_entry) & direction_up & (close > ma)
    exits = valid & ((er < er_exit) | (close < ma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits
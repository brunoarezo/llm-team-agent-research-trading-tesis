import pandas as pd
import numpy as np

PARAM_SPACE = {
    "er_n": (6, 60, "int"),
    "er_entry": (0.15, 0.70, "float"),
    "er_exit": (0.05, 0.40, "float"),
    "trend_n": (20, 250, "int"),
    "max_hold": (10, 300, "int"),
}


def _efficiency_ratio(close, er_n):
    net_change = (close - close.shift(er_n)).abs()
    path = close.diff().abs().rolling(window=er_n, min_periods=er_n).sum()
    er = net_change / path.replace(0.0, np.nan)
    return er


def indicators(df, er_n, er_entry, er_exit, trend_n, max_hold):
    close = df["close"]

    er = _efficiency_ratio(close, er_n)
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    direction_up = close > close.shift(er_n)

    out = pd.DataFrame(index=df.index)
    out["efficiency_ratio"] = er
    out["trend_sma"] = trend_sma
    out["direction_up"] = direction_up.astype(float)
    out["above_trend"] = (close > trend_sma).astype(float)
    return out


def generate_signals(df, er_n, er_entry, er_exit, trend_n, max_hold):
    close = df["close"]
    n = len(df)

    er = _efficiency_ratio(close, er_n)
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    direction_up = close > close.shift(er_n)
    above_trend = close > trend_sma

    entry_cond = (er > er_entry) & direction_up & above_trend
    entry_cond = entry_cond.fillna(False)

    exit_cond_signal = (er < er_exit) | (close < trend_sma)
    exit_cond_signal = exit_cond_signal.fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    exit_cond_vals = exit_cond_signal.values

    in_position = False
    bars_in_pos = 0

    for t in range(n):
        if in_position:
            bars_in_pos += 1
            forced_out = bars_in_pos >= max_hold
            if exit_cond_vals[t] or forced_out:
                exits[t] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_cond_vals[t]:
                entries[t] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
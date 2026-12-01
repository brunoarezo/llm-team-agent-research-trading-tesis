import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "er_len": (8, 60, "int"),
    "er_thresh": (0.2, 0.7, "float"),
    "exit_er": (0.05, 0.3, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, er_len, er_thresh, exit_er, stop_atr):
    close = df["close"]

    net_change = (close - close.shift(er_len)).abs()
    path_length = close.diff().abs().rolling(er_len, min_periods=er_len).sum()

    er = net_change / path_length.replace(0.0, np.nan)
    er = er.fillna(0.0)

    sma = close.rolling(er_len, min_periods=er_len).mean()
    close_lag = close.shift(er_len)

    atr = _atr(df, 24)

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["sma"] = sma
    out["close_lag"] = close_lag
    out["atr"] = atr
    return out


def generate_signals(df, er_len, er_thresh, exit_er, stop_atr):
    close = df["close"]
    ind = indicators(df, er_len, er_thresh, exit_er, stop_atr)

    er = ind["er"]
    sma = ind["sma"]
    close_lag = ind["close_lag"]
    atr = ind["atr"]

    valid = sma.notna() & close_lag.notna() & atr.notna()

    entries = (er > er_thresh) & (close > close_lag) & (close > sma) & valid
    entries = entries.fillna(False)

    running_max = close.cummax()
    trail_stop = running_max - stop_atr * atr

    exits_signal = (er < exit_er) | (close < trail_stop)
    exits = exits_signal.fillna(False) & valid

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_n": (2, 10, "int"),
    "rsi_buy": (5, 30, "int"),
    "rsi_sell": (50, 85, "int"),
    "sma_n": (5, 50, "int"),
    "max_hold": (3, 20, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def indicators(df, rsi_n, rsi_buy, rsi_sell, sma_n, max_hold):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["sma"] = sma
    out["close_minus_sma"] = close - sma
    return out


def generate_signals(df, rsi_n, rsi_buy, rsi_sell, sma_n, max_hold):
    close = df["close"]
    ind = indicators(df, rsi_n, rsi_buy, rsi_sell, sma_n, max_hold)
    rsi = ind["rsi"]
    sma = ind["sma"]

    valid = rsi.notna() & sma.notna()

    long_signal = (rsi < rsi_buy) & (close < sma) & valid
    exit_signal = ((rsi > rsi_sell) | (close > sma)) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    long_arr = long_signal.to_numpy()
    exit_arr = exit_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if long_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
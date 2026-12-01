import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 250, "int"),
    "rsi_len": (5, 21, "int"),
    "rsi_entry": (15.0, 40.0, "float"),
    "rsi_exit": (55.0, 80.0, "float"),
    "max_hold": (5, 30, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def indicators(df, trend_len, rsi_len, rsi_entry, rsi_exit, max_hold):
    close = df["close"]

    trend_sma = close.rolling(trend_len, min_periods=trend_len).mean()
    exit_sma = close.rolling(10, min_periods=10).mean()
    rsi = _rsi(close, rsi_len)

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["exit_sma"] = exit_sma
    out["rsi"] = rsi
    out["close_above_trend"] = close > trend_sma
    out["close_falling"] = close < close.shift(1)
    out["rsi_entry_level"] = rsi_entry
    out["rsi_exit_level"] = rsi_exit
    out["max_hold"] = max_hold
    return out


def generate_signals(df, trend_len, rsi_len, rsi_entry, rsi_exit, max_hold):
    close = df["close"]
    ind = indicators(df, trend_len, rsi_len, rsi_entry, rsi_exit, max_hold)

    uptrend = ind["close_above_trend"].fillna(False)
    oversold = (ind["rsi"] < rsi_entry).fillna(False)
    still_falling = ind["close_falling"].fillna(False)

    entries = uptrend & oversold & still_falling

    rsi_recovered = (ind["rsi"] > rsi_exit).fillna(False)
    back_above_exit_sma = (close > ind["exit_sma"]).fillna(False)

    base_exit = rsi_recovered | back_above_exit_sma

    entries = entries.fillna(False)
    exits = base_exit.copy()

    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    n = len(df)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_arr[i]:
                in_position = False
                bars_held = 0
            elif bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
            else:
                exits_arr[i] = False
        else:
            exits_arr[i] = False
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
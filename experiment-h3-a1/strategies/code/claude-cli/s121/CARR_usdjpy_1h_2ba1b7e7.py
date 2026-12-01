import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 170, "int"),
    "window_hour": (0, 12, "int"),
    "hold_bars": (2, 14, "int"),
    "vol_mult": (0.2, 2.0, "float"),
    "session_bars": (4, 16, "int"),
}


def indicators(df, sma_n, window_hour, hold_bars, vol_mult, session_bars):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    session_return = close - close.shift(session_bars)
    volatility = close.diff().rolling(window=session_bars, min_periods=session_bars).std()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["session_return"] = session_return
    out["volatility"] = volatility
    out["hour"] = hour
    out["vol_threshold"] = -vol_mult * volatility
    return out


def generate_signals(df, sma_n, window_hour, hold_bars, vol_mult, session_bars):
    close = df["close"]
    ind = indicators(df, sma_n, window_hour, hold_bars, vol_mult, session_bars)

    sma = ind["sma"]
    session_return = ind["session_return"]
    vol_threshold = ind["vol_threshold"]
    hour = ind["hour"]

    trend_ok = close > sma
    carry_ok = session_return >= vol_threshold
    window_ok = hour == window_hour
    valid = sma.notna() & ind["volatility"].notna()

    raw_entries = trend_ok & carry_ok & window_ok & valid
    trend_exit = close < sma

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    raw_entries_vals = raw_entries.values
    trend_exit_vals = trend_exit.values

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            if trend_exit_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits
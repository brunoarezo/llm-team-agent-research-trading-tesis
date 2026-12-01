import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "k": (0.8, 2.5, "float"),
    "m_trend": (100, 300, "int"),
    "m_time": (10, 60, "int"),
}


def indicators(df, n, k, m_trend, m_time):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_n = close.rolling(n).mean()
    std_n = close.rolling(n).std()
    lower_band = sma_n - k * std_n
    sma_trend = close.rolling(m_trend).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["sma_n"] = sma_n
    out["std_n"] = std_n
    out["lower_band"] = lower_band
    out["sma_trend"] = sma_trend
    out["close_position"] = close_position
    out["deviation"] = sma_n - close
    return out


def generate_signals(df, n, k, m_trend, m_time):
    close = df["close"]
    ind = indicators(df, n, k, m_trend, m_time)

    sma_n = ind["sma_n"]
    lower_band = ind["lower_band"]
    sma_trend = ind["sma_trend"]
    close_position = ind["close_position"]

    valid = sma_n.notna() & lower_band.notna() & sma_trend.notna() & close_position.notna()

    uptrend = close > sma_trend
    deviated = close < lower_band
    absorbed = close_position >= 0.5

    entries = valid & uptrend & deviated & absorbed

    reverted = close >= sma_n
    stop_trend = close < sma_trend

    bars_since_entry = pd.Series(np.nan, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    n_bars = len(df)

    entries_arr = entries.to_numpy()
    reverted_arr = reverted.to_numpy()
    stop_arr = stop_trend.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            held = i - entry_idx
            if reverted_arr[i] or stop_arr[i] or held >= m_time:
                exits_arr[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
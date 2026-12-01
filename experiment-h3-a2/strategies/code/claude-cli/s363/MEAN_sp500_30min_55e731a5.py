import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "trend_n": (100, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, k, trend_n, hold_max):
    close = df["close"]

    sma_n = close.rolling(n).mean()
    returns = close.pct_change()
    std_n = returns.rolling(n).std() * close

    lower_band = sma_n - k * std_n
    sma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_n"] = sma_n
    out["std_n"] = std_n
    out["lower_band"] = lower_band
    out["sma_trend"] = sma_trend
    out["deviation"] = close - lower_band

    return out


def generate_signals(df, n, k, trend_n, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, trend_n, hold_max)

    uptrend = close > ind["sma_trend"]
    oversold = close < ind["lower_band"]

    raw_entry = oversold & uptrend
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = ind["sma_n"].values
    entry_signal_vals = raw_entry.values

    for i in range(len(df)):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            reached_mean = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            time_stop = bars_in_trade >= hold_max
            if reached_mean or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
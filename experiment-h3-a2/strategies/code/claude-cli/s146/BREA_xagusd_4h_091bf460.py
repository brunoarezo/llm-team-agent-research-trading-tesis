import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),
    "m_trend": (80, 250, "int"),
    "k_exit": (5, 30, "int"),
    "h_bars": (20, 120, "int"),
}


def indicators(df, n_breakout, m_trend, k_exit, h_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_n = high.shift(1).rolling(window=n_breakout).max()
    donchian_low_k = low.shift(1).rolling(window=k_exit).min()
    sma_m = close.rolling(window=m_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_n"] = donchian_high_n
    out["donchian_low_k"] = donchian_low_k
    out["sma_m"] = sma_m
    out["close"] = close
    return out


def generate_signals(df, n_breakout, m_trend, k_exit, h_bars):
    ind = indicators(df, n_breakout, m_trend, k_exit, h_bars)
    close = ind["close"]

    breakout_up = close > ind["donchian_high_n"]
    trend_filter = close > ind["sma_m"]

    entries = (breakout_up & trend_filter).fillna(False)

    breakdown = close < ind["donchian_low_k"]

    entries_idx = np.where(entries.to_numpy())[0]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    breakdown_arr = breakdown.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entries.iat[i]:
                in_position = True
                bars_in_trade = 0
                entry_i = i
        else:
            bars_in_trade += 1
            if breakdown_arr[i]:
                exits.iat[i] = True
                in_position = False
            elif bars_in_trade >= h_bars:
                exits.iat[i] = True
                in_position = False

    return entries, exits
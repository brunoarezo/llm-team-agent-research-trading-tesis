import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (60, 200, "int"),
    "m_trend": (200, 600, "int"),
    "k_exit": (15, 80, "int"),
    "hold_max": (100, 400, "int"),
}


def indicators(df, n_entry, m_trend, k_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_entry = int(n_entry)
    m_trend = int(m_trend)
    k_exit = int(k_exit)

    donchian_high_prev = high.rolling(n_entry).max().shift(1)
    donchian_low_prev_exit = low.rolling(k_exit).min().shift(1)
    trend_sma = close.rolling(m_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev_exit"] = donchian_low_prev_exit
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, n_entry, m_trend, k_exit, hold_max):
    ind = indicators(df, n_entry, m_trend, k_exit, hold_max)
    close = ind["close"]

    entry_raw = (close > ind["donchian_high_prev"]) & (close > ind["trend_sma"])
    exit_channel_raw = close < ind["donchian_low_prev_exit"]

    entry_raw = entry_raw.fillna(False)
    exit_channel_raw = exit_channel_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = int(hold_max)
    in_position = False
    bars_in_trade = 0

    entry_vals = entry_raw.values
    exit_vals = exit_channel_raw.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits
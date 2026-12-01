import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 80, "int"),
    "exit_n": (4, 30, "int"),
    "trend_ma": (30, 300, "int"),
}


def indicators(df, entry_n, exit_n, trend_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    donchian_high = prev_high.rolling(window=entry_n, min_periods=entry_n).max()
    donchian_low = prev_low.rolling(window=exit_n, min_periods=exit_n).min()
    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high
    out["donchian_low_exit"] = donchian_low
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, trend_ma):
    ind = indicators(df, entry_n, exit_n, trend_ma)
    close = ind["close"]

    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    trend_sma = ind["trend_sma"]

    prev_close = close.shift(1)
    prev_trend_sma = trend_sma.shift(1)

    entries = (close > donchian_high_entry) & (close > trend_sma)
    entries = entries.fillna(False)

    exit_channel = close < donchian_low_exit
    exit_trend_cross = (close < trend_sma) & (prev_close >= prev_trend_sma)

    exits = exit_channel | exit_trend_cross
    exits = exits.fillna(False)

    return entries, exits
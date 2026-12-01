import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "sma_fast": (5, 30, "int"),
    "sma_trend": (50, 150, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, donchian_n, sma_fast, sma_trend, exit_n, hold_max):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low = close.shift(1).rolling(exit_n).min()
    sma_fast_s = close.rolling(sma_fast).mean()
    sma_trend_s = close.rolling(sma_trend).mean()

    return pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "sma_fast": sma_fast_s,
            "sma_trend": sma_trend_s,
        },
        index=df.index,
    )


def generate_signals(df, donchian_n, sma_fast, sma_trend, exit_n, hold_max):
    ind = indicators(df, donchian_n, sma_fast, sma_trend, exit_n, hold_max)
    close = df["close"]

    trend_ok = ind["sma_fast"].shift(1) > ind["sma_trend"].shift(1)
    breakout = close > ind["donchian_high"]
    entries = (breakout & trend_ok).fillna(False)

    exit_level = (close < ind["donchian_low"]).fillna(False)

    n = len(df)
    bar_pos = np.arange(n)
    entry_positions = np.where(entries.values, bar_pos, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill().values

    has_open = ~np.isnan(last_entry_pos)
    bars_since_entry = np.where(has_open, bar_pos - last_entry_pos, np.nan)
    exit_time = has_open & (bars_since_entry >= hold_max)

    exits = exit_level | pd.Series(exit_time, index=df.index)

    return entries.astype(bool), exits.astype(bool)
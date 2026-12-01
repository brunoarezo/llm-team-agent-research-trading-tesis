import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (5, 40, "int"),
    "ema_slow": (40, 140, "int"),
    "persist_bars": (2, 8, "int"),
    "exit_ema": (5, 25, "int"),
}


def indicators(df, ema_fast, ema_slow, persist_bars, exit_ema):
    close = df["close"]

    ema_fast_series = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_series = close.ewm(span=ema_slow, adjust=False).mean()
    exit_ema_series = close.ewm(span=exit_ema, adjust=False).mean()

    above_fast = (close > ema_fast_series).astype(int)
    persist_count = above_fast.rolling(window=persist_bars, min_periods=persist_bars).sum()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast_series
    out["ema_slow"] = ema_slow_series
    out["exit_ema"] = exit_ema_series
    out["above_fast_count"] = persist_count
    out["trend_up"] = (ema_fast_series > ema_slow_series).astype(int)
    out["below_exit_ema"] = (close < exit_ema_series).astype(int)

    return out


def generate_signals(df, ema_fast, ema_slow, persist_bars, exit_ema):
    ind = indicators(df, ema_fast, ema_slow, persist_bars, exit_ema)

    trend_up = ind["trend_up"] == 1
    persisted = ind["above_fast_count"] >= persist_bars
    below_exit = ind["below_exit_ema"] == 1

    entries = (trend_up & persisted).fillna(False)
    exits = below_exit.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_win": (3, 20, "int"),
    "comp_ratio": (0.3, 0.9, "float"),
    "comp_bars": (2, 15, "int"),
    "brk_win": (5, 40, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, comp_win, comp_ratio, comp_bars, brk_win, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    R = bar_range.rolling(comp_win, min_periods=comp_win).mean()
    R_hist = R.rolling(250, min_periods=50).mean()

    compressed = R < (comp_ratio * R_hist)
    compressed = compressed.fillna(False)

    reset_grp = (~compressed).cumsum()
    comp_streak = compressed.groupby(reset_grp).cumsum()

    compression_active = comp_streak >= comp_bars

    upper_channel = high.rolling(brk_win, min_periods=brk_win).max().shift(1)
    lower_channel = low.rolling(brk_win, min_periods=brk_win).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["range"] = bar_range
    out["R"] = R
    out["R_hist"] = R_hist
    out["comp_streak"] = comp_streak
    out["compression_active"] = compression_active
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    return out


def generate_signals(df, comp_win, comp_ratio, comp_bars, brk_win, hold_bars):
    ind = indicators(df, comp_win, comp_ratio, comp_bars, brk_win, hold_bars)
    close = df["close"]

    compression_prev = ind["compression_active"].shift(1).fillna(False)
    breakout_up = close > ind["upper_channel"]

    entries = (compression_prev & breakout_up).fillna(False)

    channel_exit = (close < ind["lower_channel"]).fillna(False)
    time_exit = entries.shift(hold_bars).fillna(False)

    exits = (channel_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits
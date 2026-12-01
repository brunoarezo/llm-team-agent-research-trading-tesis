import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_len": (15, 70, "int"),
    "trend_len": (120, 420, "int"),
    "exit_len": (6, 30, "int"),
    "max_hold": (30, 160, "int"),
}


def indicators(df, brk_len, trend_len, exit_len, max_hold):
    close = df["close"]

    donchian_high = close.rolling(brk_len, min_periods=brk_len).max()
    donchian_low = close.rolling(exit_len, min_periods=exit_len).min()
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_trend"] = sma_trend
    out["close"] = close
    out["above_trend"] = close > sma_trend
    out["at_breakout_high"] = close >= donchian_high
    out["below_exit_low"] = close <= donchian_low
    return out


def generate_signals(df, brk_len, trend_len, exit_len, max_hold):
    close = df["close"]

    donchian_high = close.rolling(brk_len, min_periods=brk_len).max()
    donchian_low = close.rolling(exit_len, min_periods=exit_len).min()
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    regime_ok = close > sma_trend
    breakout = close >= donchian_high

    raw_entry = (breakout & regime_ok).fillna(False)
    raw_exit_channel = (close <= donchian_low).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.to_numpy()
    exit_channel_vals = raw_exit_channel.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_channel_vals[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits
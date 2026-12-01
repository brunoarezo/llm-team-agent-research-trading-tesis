import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_bars": (5, 40, "int"),
    "trend_len": (20, 160, "int"),
    "atr_mult": (0.5, 3.5, "float"),
    "max_hold": (5, 55, "int"),
}


def indicators(df, break_bars, trend_len, atr_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    rolling_max_close = close.shift(1).rolling(break_bars).max()

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_past = sma_trend.shift(trend_len)

    median_vol = volume.rolling(trend_len).median()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["rolling_max_close"] = rolling_max_close
    out["sma_trend"] = sma_trend
    out["sma_trend_past"] = sma_trend_past
    out["median_vol"] = median_vol
    out["volume"] = volume
    out["atr"] = atr
    return out


def generate_signals(df, break_bars, trend_len, atr_mult, max_hold):
    ind = indicators(df, break_bars, trend_len, atr_mult, max_hold)

    close = df["close"]
    low = df["low"]

    new_close_high = close > ind["rolling_max_close"]
    program_running = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_past"])
    activity_ok = df["volume"] >= ind["median_vol"]

    valid = ind["rolling_max_close"].notna() & ind["sma_trend_past"].notna() & ind["median_vol"].notna() & ind["atr"].notna()

    raw_entry_signal = new_close_high & program_running & activity_ok & valid
    raw_entry_signal = raw_entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_price = np.nan

    atr_vals = ind["atr"].to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()
    signal_vals = raw_entry_signal.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = (low_vals[i] < stop_price) or (bars_held >= max_hold)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_price = np.nan
            continue

        if signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            stop_price = close_vals[i] - atr_mult * atr_vals[i]

    return entries, exits
import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (60, 450, "int"),
    "hi_lookback": (15, 70, "int"),
    "pb_min_atr": (0.5, 2.5, "float"),
    "pb_max_atr": (2.5, 7.0, "float"),
    "hold_bars": (8, 40, "int"),
}


def indicators(df, trend_ma, hi_lookback, pb_min_atr, pb_max_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(trend_ma).mean()
    sma_ref = sma.shift(trend_ma)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    hi = close.rolling(hi_lookback).max()
    dd = (hi - close) / atr

    mid = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_ref"] = sma_ref
    out["atr"] = atr
    out["hi"] = hi
    out["dd"] = dd
    out["mid"] = mid
    return out


def generate_signals(df, trend_ma, hi_lookback, pb_min_atr, pb_max_atr, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_ma, hi_lookback, pb_min_atr, pb_max_atr, hold_bars)
    sma = ind["sma"]
    sma_ref = ind["sma_ref"]
    hi = ind["hi"]
    dd = ind["dd"]
    mid = ind["mid"]

    trend_ok = (close > sma) & (sma > sma_ref)
    pullback_ok = (dd >= pb_min_atr) & (dd <= pb_max_atr)
    stabilize_ok = (close > open_) & (close > mid)

    entry_cond = trend_ok & pullback_ok & stabilize_ok
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    hi_vals = hi.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()

    in_position = False
    bars_in_trade = 0
    hi_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            s = sma_vals[i]

            exit_now = False
            if bars_in_trade >= hold_bars:
                exit_now = True
            elif not np.isnan(hi_at_entry) and c > hi_at_entry:
                exit_now = True
            elif not np.isnan(s) and c < s:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                hi_at_entry = np.nan
        else:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                hi_at_entry = hi_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits
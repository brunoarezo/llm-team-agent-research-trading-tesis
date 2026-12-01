import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "atr_lookback": (5, 30, "int"),
    "close_pos_thresh": (0.5, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def _atr(df, atr_lookback):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()
    return atr


def indicators(df, drop_atr, atr_lookback, close_pos_thresh, hold_bars):
    prev_close = df["close"].shift(1)
    atr = _atr(df, atr_lookback)

    bar_range = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    drop_threshold = prev_close - drop_atr * atr
    drop_magnitude = prev_close - df["low"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_close"] = prev_close
    out["close_pos"] = close_pos
    out["drop_threshold"] = drop_threshold
    out["drop_magnitude"] = drop_magnitude
    out["net_change"] = df["close"] - prev_close
    return out


def generate_signals(df, drop_atr, atr_lookback, close_pos_thresh, hold_bars):
    ind = indicators(df, drop_atr, atr_lookback, close_pos_thresh, hold_bars)

    cond_drop = df["low"] < ind["drop_threshold"]
    cond_close_pos = ind["close_pos"] >= close_pos_thresh
    cond_net_negative = df["close"] < ind["prev_close"]

    valid = ind["atr"].notna() & ind["close_pos"].notna()

    entries = cond_drop & cond_close_pos & cond_net_negative & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        entry_high = high_vals[i]
        exit_pos = None
        end = min(target, n - 1)
        for j in range(i + 1, end + 1):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end if end > i else min(i + 1, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits
import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (20, 220, "int"),
    "pullback_atr": (0.1, 2.5, "float"),
    "trail_atr": (1.5, 7.0, "float"),
    "max_hold": (10, 100, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def indicators(df, ma_len, pullback_atr, trail_atr, max_hold):
    ma = df["close"].rolling(ma_len).mean()
    ma_prev10 = ma.shift(10)
    ma_rising = ma > ma_prev10
    atr14 = _atr(df, 14)
    close_above_ma = df["close"] > ma
    dist_to_ma = df["close"] - ma
    close_3ago = df["close"].shift(3)
    pullback_recent = (dist_to_ma < pullback_atr * atr14) | (df["close"] < close_3ago)
    bull_bar = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev10"] = ma_prev10
    out["ma_rising"] = ma_rising.astype(float)
    out["atr14"] = atr14
    out["close_above_ma"] = close_above_ma.astype(float)
    out["dist_to_ma"] = dist_to_ma
    out["pullback_recent"] = pullback_recent.astype(float)
    out["bull_bar"] = bull_bar.astype(float)
    return out


def generate_signals(df, ma_len, pullback_atr, trail_atr, max_hold):
    ind = indicators(df, ma_len, pullback_atr, trail_atr, max_hold)

    trend_ok = (ind["close_above_ma"] > 0) & (ind["ma_rising"] > 0)
    pullback_ok = ind["pullback_recent"] > 0
    resumption = ind["bull_bar"] > 0

    entries_raw = trend_ok & pullback_ok & resumption
    entries_raw = entries_raw.fillna(False)

    ma = ind["ma"]
    atr14 = ind["atr14"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_close = -np.inf

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr14.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                highest_close = close_vals[i]
        else:
            if close_vals[i] > highest_close:
                highest_close = close_vals[i]

            exit_now = False

            if not np.isnan(atr_vals[i]):
                trail_level = highest_close - trail_atr * atr_vals[i]
                if close_vals[i] < trail_level:
                    exit_now = True

            if not exit_now and not np.isnan(ma_vals[i]):
                if close_vals[i] < ma_vals[i]:
                    exit_now = True

            if not exit_now and (i - entry_idx) >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_close = -np.inf

    return entries, exits